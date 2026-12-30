"""FoldKVCache: Reversible Virtual-Memory KV Cache for HuggingFace Transformers.

Implements the audited M7+M8 stack (Gates 11A-v2, 15, 16A, 16B, 17A, 17D) backed by
Lean 4 Modules 20, 22, 23 (RingBufferRoPEKVShareLaws, FoldCoreVirtualMemoryLaws,
FoldCoreGaugeCapitalBridge):
  1. Exact hot sinks [0..S) + exact sliding window of width W (plus optional opt-in
     ``dense_first_layers`` keeping the earliest N layers uncompressed/dense).
  2. Automatic block-aligned archiving of exited history into a contiguous bit-packed
     3-bit KIVI cold arena (``PackedKIVIArena``, exact 3.0 bits/elem resident!) paired
     with compact FP16 contiguous 4-bit-quantized pre-RoPE IR-Key radar slabs.
  3. Optional sub-linear Semantic IVF Level-1 cluster index (Gate 16A Part 3).
  4. Optional Window-Anchored Content-Frame Position Re-Basing (Gate 17D / Lean M22),
     keeping every rotary position strictly bounded independent of sequence length T.
  5. Honest whole-cache byte accounting (sinks + window + unfolded + radar + cold archive),
     reporting both theoretical packed and actual allocated resident tensor bytes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
import math
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

from coherence_llm.memory.ivf import SphericalIVFIndex
from coherence_llm.memory.quant import (
    PackedKIVIArena,
    PackedKIVIBlock,
    pack_kivi_groupwise,
    quantize_4bit_clean,
    quantize_nbit_clean,
    unpack_kivi_groupwise,
)
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import (
    ModelGeometrySpec,
    compute_rope_ir_mask,
    extract_inv_freq,
    inspect_model,
)


class _RadarSlab:
    """Contiguous FP16 block-radar slab ``[B, n_kv, cap, d_h]`` with zero ``torch.cat`` duplication.

    Supports sequence indexing (``len``, ``bool``, ``[i]`` -> ``[B, n_kv, 1, d_h]``, iteration)
    for drop-in compatibility with existing callers/tests while eliminating FP32 list bloat.
    """

    def __init__(self) -> None:
        self.count: int = 0
        self.capacity: int = 0
        self.buf: torch.Tensor | None = None

    def clear(self) -> None:
        self.count = 0
        self.capacity = 0
        self.buf = None

    def __len__(self) -> int:
        return self.count

    def __bool__(self) -> bool:
        return self.count > 0

    def append(self, x: torch.Tensor, *, target_device: torch.device | None = None) -> None:
        # x has shape [B, n_kv, 1, d_h]
        self.append_batch(x, target_device=target_device)

    def append_batch(self, x: torch.Tensor, *, target_device: torch.device | None = None) -> None:
        # x has shape [B, n_kv, M, d_h]
        m = int(x.shape[2])
        if m == 0:
            return
        dev = target_device if target_device is not None else x.device
        x16 = x.detach().to(device=dev, dtype=torch.float16)
        need = self.count + m
        if need > self.capacity or self.buf is None:
            step = 16 if need <= 64 else (64 if need <= 256 else 128)
            new_cap = ((need + step - 1) // step) * step
            B_b, n_kv, _, d_h = x16.shape
            new_buf = torch.empty((B_b, n_kv, new_cap, d_h), dtype=torch.float16, device=dev)
            if self.buf is not None and self.count > 0:
                new_buf[:, :, : self.count, :].copy_(self.buf[:, :, : self.count, :])
            self.buf = new_buf
            self.capacity = new_cap
        self.buf[:, :, self.count : need, :].copy_(x16)
        self.count = need

    def as_tensor(self, device: torch.device, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.buf is None or self.count == 0:
            raise RuntimeError("Empty _RadarSlab")
        view = self.buf[:, :, : self.count, :]
        if view.device != device or (dtype is not None and view.dtype != dtype):
            return view.to(device=device, dtype=dtype if dtype is not None else view.dtype)
        return view

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self.count
        if idx < 0 or idx >= self.count or self.buf is None:
            raise IndexError(idx)
        return self.buf[:, :, idx : idx + 1, :]

    def __iter__(self) -> Iterator[torch.Tensor]:
        for i in range(self.count):
            yield self[i]

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats == 1 or self.buf is None:
            return
        self.buf = self.buf.repeat_interleave(repeats, dim=0).contiguous()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.buf is None:
            return
        idx = indices.to(device=self.buf.device, dtype=torch.long)
        self.buf = self.buf.index_select(0, idx).contiguous()

    def occupied_bytes(self) -> int:
        if self.buf is None or self.count == 0:
            return 0
        return int(self.buf[:, :, : self.count, :].numel() * self.buf.element_size())

    def allocated_bytes(self) -> int:
        if self.buf is None:
            return 0
        return int(self.buf.numel() * self.buf.element_size())

    def resident_bytes(self) -> int:
        return self.allocated_bytes()

    def to_cpu_list(self) -> list[torch.Tensor]:
        if self.buf is None or self.count == 0:
            return []
        cpu_t = self.buf[:, :, : self.count, :].detach().cpu()
        return [cpu_t[:, :, i : i + 1, :].clone() for i in range(self.count)]

    def load_from_list(self, items: list[torch.Tensor], *, target_device: torch.device) -> None:
        self.clear()
        if not items:
            return
        cat = torch.cat(items, dim=2).detach().to(device=target_device, dtype=torch.float16).contiguous()
        self.buf = cat
        self.count = int(cat.shape[2])
        self.capacity = self.count


@dataclass
class FoldKVConfig:
    """Configuration for ``FoldKVCache`` reversible virtual memory."""

    block_size: int = 32
    sink_tokens: int = 4
    window_size: int = 256
    k_unfold: int = 8
    prefill_k_unfold: int | None = None  # Optional override k_unfold for L_q > 1 prefill (None = same as k_unfold; 0 = fast window-only ingestion)
    prefill_unfold_stride: int = 1       # Inside bulk_prefill() with prefill_k_unfold > 0: unfold every N-th chunk (1 = every chunk; >1 = strided)
    cold_bits: int | None = 3           # 3 = audited bit-packed KIVI-3 cold shadow; 2 with hadamard_lm; None/16 = exact lossless
    cold_bits_boundary: int | None = None  # Optional higher cold bit-width on first 2 folded & last 2 layers (mixed-bit cold archive)
    cold_codec: str = "kivi"            # "kivi" (min/scale uniform) | "hadamard_lm" (RHT_T(K)+RHT_D(V) + N(0,1) Lloyd-Max)
    cold_rotate_seed: int = 1337        # Deterministic seed for cold_codec="hadamard_lm" orthogonal RHT signs
    kivi_group_size: int = 64
    radar_mode: str = "auto"            # "auto" | "ir_centroid_clean" | "content_ir_box" | "depth_adaptive_ir" | "exact_oracle"
    radar_center_bath: str = "none"     # "none" | "schur_proj" | "unit_centered" (strictly causal Rank-1 bath-mean cone suppression)
    radar_subblocks: int = 1            # Sub-block radar centroids per archived block (1 = standard; 4 = 8-tok sub-centroids in 32-tok blocks)
    keep_inactive_radars: bool = True   # True = maintain both lab & pre-RoPE backup radars; False = active-frame only (2x faster archiving)
    envelope_layer_frac: float = 1.0 / 3.0  # Early lexical fraction (ceil(L/3)) using Clean Pre-RoPE IR Envelope in depth_adaptive_ir mode
    envelope_bits: int = 4              # Clean floor/ceil quantization bits for Pre-RoPE IR Envelope (4 or 8)
    seam_halo: int = 0                  # Optional +-token boundary overlap halo unfolded around selected blocks (0 extra index bytes)
    dense_first_layers: int = 0         # Optional opt-in count of earliest layers kept dense/uncompressed (0 = fold all layers)
    dense_layers: tuple[int, ...] = ()  # Optional explicit layer indices kept dense (e.g. from discover_living_bands)
    dense_rope_mode: str = "raw"        # "raw" | "slow_clamp" (bounded slow-plane phase) | "rebased_fp16" (lossless FP16 content-frame re-basing)
    dense_native_max_pos: int = 0       # Model native max_position_embeddings for slow_clamp (auto-filled by from_model)
    dense_rebased_k: int = 48           # Unfold page budget for dense layers when dense_rope_mode == "rebased_fp16"
    adaptive_k_max: int = 0             # > k_unfold enables Participation-Ratio adaptive page widening (0 = fixed k_unfold)
    adaptive_k_pr_gain: float = 1.5     # k_eff(b,h,q) = clip(ceil(gain * PR(p)), k_unfold, adaptive_k_max)
    adaptive_k_temp: float = 1.0        # Softmax temperature on attention-scaled radar scores for PR(p)
    adaptive_k_calibrate: str = "raw"   # "raw" | "std" (bath score-spread normalized scale-free z-score temperature)
    adaptive_k_prefill: bool = True     # True = exact token-by-token causal invariance; False = decode-only (L_q==1) widening
    index_mode: str = "flat"            # "flat" | "ivf"
    ivf_clusters: int = 32
    ivf_nprobe: int = 6
    rebase_positions: bool = False      # Gate 17D 64K window-anchored content-frame position re-basing
    rebase_sync_heads: bool = False     # Pool block scores across n_kv heads for a shared layer-wide virtual position chart
    rebase_sync_mode: str = "raw"       # "raw" (legacy max across heads) | "zscore" (dimensionless per-head SNR fusion before max)
    decode_lock_chart: bool = False     # Lock unfolded page set across contiguous decode tokens (zero inter-digit delta jitter)
    decode_lock_steps: int = 16         # Max consecutive L_q==1 decode tokens reusing a locked page chart
    offload_cold_to_cpu: bool = True

    def __post_init__(self) -> None:
        if self.dense_layers:
            cleaned = tuple(sorted(set(int(x) for x in self.dense_layers)))
            if any(x < 0 for x in cleaned):
                raise ValueError(f"dense_layers must contain non-negative indices, got {cleaned}")
            self.dense_layers = cleaned
        else:
            self.dense_layers = ()
        if self.dense_first_layers < 0:
            raise ValueError(f"dense_first_layers must be >= 0, got {self.dense_first_layers}")
        if self.prefill_k_unfold is not None and int(self.prefill_k_unfold) < 0:
            raise ValueError(f"prefill_k_unfold must be >= 0 or None, got {self.prefill_k_unfold}")
        if int(self.prefill_unfold_stride) < 1:
            raise ValueError(f"prefill_unfold_stride must be >= 1, got {self.prefill_unfold_stride}")
        if self.rebase_sync_mode not in ("raw", "zscore"):
            raise ValueError(f"Unsupported rebase_sync_mode: {self.rebase_sync_mode!r}")
        if self.cold_codec not in ("kivi", "hadamard_lm"):
            raise ValueError(f"Unsupported cold_codec: {self.cold_codec!r}")
        if self.cold_bits_boundary is not None and not (1 <= int(self.cold_bits_boundary) <= 16):
            raise ValueError(f"cold_bits_boundary must be in [1, 16] or None, got {self.cold_bits_boundary}")
        if self.cold_codec == "hadamard_lm":
            if self.cold_bits is not None and self.cold_bits < 16 and self.cold_bits not in (2, 3, 4):
                raise ValueError(f"cold_codec='hadamard_lm' supports cold_bits in (2, 3, 4) or None/16, got {self.cold_bits}")
            if (
                self.cold_bits_boundary is not None
                and self.cold_bits_boundary < 16
                and self.cold_bits_boundary not in (2, 3, 4)
            ):
                raise ValueError(
                    f"cold_codec='hadamard_lm' supports cold_bits_boundary in (2, 3, 4) or None/16, got {self.cold_bits_boundary}"
                )
        if self.radar_center_bath not in ("none", "schur_proj", "unit_centered"):
            raise ValueError(f"Unsupported radar_center_bath: {self.radar_center_bath!r}")
        if self.radar_subblocks < 1 or (self.block_size % self.radar_subblocks) != 0:
            raise ValueError(
                f"radar_subblocks must be >= 1 and evenly divide block_size={self.block_size}, got {self.radar_subblocks}"
            )
        if self.dense_rope_mode not in ("raw", "slow_clamp", "rebased_fp16"):
            raise ValueError(f"Unsupported dense_rope_mode: {self.dense_rope_mode!r}")
        if self.dense_native_max_pos < 0:
            raise ValueError(f"dense_native_max_pos must be >= 0, got {self.dense_native_max_pos}")
        if self.dense_rebased_k < 0:
            raise ValueError(f"dense_rebased_k must be >= 0, got {self.dense_rebased_k}")
        if self.adaptive_k_max < 0:
            raise ValueError(f"adaptive_k_max must be >= 0, got {self.adaptive_k_max}")
        if self.adaptive_k_pr_gain <= 0.0 or not math.isfinite(self.adaptive_k_pr_gain):
            raise ValueError(f"adaptive_k_pr_gain must be finite and > 0, got {self.adaptive_k_pr_gain}")
        if self.adaptive_k_temp <= 0.0 or not math.isfinite(self.adaptive_k_temp):
            raise ValueError(f"adaptive_k_temp must be finite and > 0, got {self.adaptive_k_temp}")
        if self.adaptive_k_calibrate not in ("raw", "std"):
            raise ValueError(f"Unsupported adaptive_k_calibrate: {self.adaptive_k_calibrate!r}")
        if self.decode_lock_steps < 1:
            raise ValueError(f"decode_lock_steps must be >= 1, got {self.decode_lock_steps}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dense_layers"] = list(self.dense_layers)
        return d


def select_dense_layers_from_bands(
    report: Any,
    *,
    max_dense_layers: int = 2,
    strategy: str = "anchor0_top_q2",
) -> tuple[int, ...]:
    """Select dense layer indices for ``FoldKVConfig(dense_layers=...)`` from a ``BandDiscoveryReport``.

    Pure geometry (zero domain overlap): pairs Layer 0 lexical anchoring with the highest-scoring
    entity-lock Q2 layers discovered by ``discover_living_bands(model, tokenizer)``.

    Strategies:
      - ``"anchor0_top_q2"`` (default): Anchor layer ``0`` + top ``max_dense_layers - 1`` Q2 layers by score.
      - ``"top_q2"``: Top ``max_dense_layers`` Q2 layers strictly by descending unicity score (no Layer 0 anchor).
      - ``"earliest_q2"``: Anchor layer ``0`` + earliest ``max_dense_layers - 1`` Q2 layers in depth order.
    """
    n_req = max(0, int(max_dense_layers))
    num_layers = int(getattr(report, "num_layers", 0))
    if n_req == 0 or num_layers <= 0:
        return ()
    n_req = min(n_req, num_layers)

    q2_layers = tuple(int(x) for x in getattr(report, "q2_layers", ()))
    q2_scores = tuple(float(s) for s in getattr(report, "q2_scores", (0.0,) * len(q2_layers)))
    if len(q2_scores) != len(q2_layers):
        q2_scores = (0.0,) * len(q2_layers)

    if strategy not in ("anchor0_top_q2", "top_q2", "earliest_q2"):
        raise ValueError(f"Unsupported dense band strategy: {strategy!r}")

    chosen: list[int] = []
    if strategy in ("anchor0_top_q2", "earliest_q2"):
        chosen.append(0)

    if strategy == "earliest_q2":
        ordered_q2 = sorted(q2_layers)
    else:
        ordered_q2 = [li for li, _ in sorted(zip(q2_layers, q2_scores), key=lambda t: (-t[1], t[0]))]

    for li in ordered_q2:
        if len(chosen) >= n_req:
            break
        if 0 <= li < num_layers and li not in chosen:
            chosen.append(li)

    # Deterministic fallback if a tiny model had fewer Q2 candidates than requested
    for li in range(num_layers):
        if len(chosen) >= n_req:
            break
        if li not in chosen:
            chosen.append(li)

    return tuple(sorted(chosen))


class FoldKVLayer(CacheLayerMixin):
    """Per-layer reversible virtual-memory KV state compatible with HF ``Cache``."""

    is_sliding = False

    def __init__(
        self,
        *,
        layer_idx: int,
        config: FoldKVConfig,
        head_dim: int,
        inv_freq: torch.Tensor | None = None,
        ir_mask: torch.Tensor | None = None,
        radar_mode: str = "ir_centroid_clean",
        is_global: bool = True,
        is_dense_override: bool = False,
        use_ir_envelope: bool = False,
        envelope_bits: int = 4,
        cold_bits_override: int | None | object = ...,
        base_k_unfold_override: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.config = config
        self.head_dim = int(head_dim)
        self.inv_freq = inv_freq.detach().float().clone() if inv_freq is not None else None
        self.ir_mask = (
            ir_mask.detach().bool().clone()
            if ir_mask is not None
            else compute_rope_ir_mask(self.inv_freq, self.head_dim, block_size=config.block_size)
        )
        self.radar_mode = radar_mode
        self.is_global = bool(is_global)
        self.is_dense_override = bool(is_dense_override)
        self.use_ir_envelope = bool(use_ir_envelope) and (not self.is_dense_override)
        self.envelope_bits = int(envelope_bits)
        self.cold_bits: int | None = (
            config.cold_bits if cold_bits_override is ... else cold_bits_override  # type: ignore[assignment]
        )
        self.base_k_unfold: int = (
            int(config.k_unfold) if base_k_unfold_override is None else int(base_k_unfold_override)
        )

        self.reset()

    def reset(self) -> None:
        self.total_tokens: int = 0
        self.archived_tokens: int = 0
        self.k_sink: torch.Tensor | None = None          # [B, n_kv, <=S, d_h] (lab-frame)
        self.v_sink: torch.Tensor | None = None
        self.k_sink_pre: torch.Tensor | None = None      # content-frame sinks (for re-basing)
        self.k_window: torch.Tensor | None = None        # [B, n_kv, <=W+B-1, d_h] (or view into dense slab)
        self.v_window: torch.Tensor | None = None
        self.k_window_pre: torch.Tensor | None = None    # content-frame window
        self.window_positions: torch.Tensor | None = None  # [L_w] float32 on CPU (zero GPU syncs!)
        # Pre-allocated capacity-grown dense slab backing k_window / v_window when is_dense_override=True
        self._dense_k_buf: torch.Tensor | None = None
        self._dense_v_buf: torch.Tensor | None = None
        self._dense_cap: int = 0

        # Contiguous bit-packed cold block arenas (dim 0 = block_idx)
        self.cold_blocks: PackedKIVIArena = PackedKIVIArena()
        self.cold_blocks_pre: PackedKIVIArena = PackedKIVIArena()

        # Compact contiguous FP16 radar slabs (no FP32 list duplication!)
        self.radar_centroids_pre: _RadarSlab = _RadarSlab()
        self.radar_centroids_lab: _RadarSlab = _RadarSlab()
        self.radar_box_min: _RadarSlab = _RadarSlab()
        self.radar_box_max: _RadarSlab = _RadarSlab()
        self.radar_box_min_pre: _RadarSlab = _RadarSlab()
        self.radar_box_max_pre: _RadarSlab = _RadarSlab()
        self.radar_sub_pre: _RadarSlab = _RadarSlab()
        self.radar_sub_lab: _RadarSlab = _RadarSlab()
        self.block_mean_pos: list[float] = []
        # Strictly causal running sum of archived IR centroids for Rank-1 bath cone suppression
        self._bath_sum_pre: torch.Tensor | None = None
        self._bath_sum_lab: torch.Tensor | None = None
        self._sub_bath_sum_pre: torch.Tensor | None = None
        self._sub_bath_sum_lab: torch.Tensor | None = None

        # Cached per-batch-row IVF indices & lazy zero-sync telemetry
        self._ivf_index: list[SphericalIVFIndex] | None = None
        self._ivf_built_blocks: int = 0
        self._ivf_anchor_blocks: int = 0
        self._last_ivf_scanned_val: float | torch.Tensor = 0.0
        self._last_unique_unfolded_val: float | torch.Tensor = 0.0
        self._last_radar_pr_val: float | torch.Tensor = 0.0
        self._last_adaptive_k_val: float | torch.Tensor = 0.0
        self.last_adaptive_k_max: int = 0

        # Optional decode-step-locked page chart state
        self._locked_top_blk: torch.Tensor | None = None
        self._locked_blk_valid: torch.Tensor | None = None
        self._locked_remaining: int = 0
        self._locked_n_b: int = 0

        # Optional diagnostic hook capture (off by default -> 0 overhead in production)
        self._capture_diag_scores: bool = False
        self._last_diag_blk_score: torch.Tensor | None = None

        # Active unfolded slice (optional, used by standard Cache.update() without query hooks)
        self._active_unfolded_k: torch.Tensor | None = None
        self._active_unfolded_v: torch.Tensor | None = None
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None

    def clear_decode_lock(self) -> None:
        self._locked_top_blk = None
        self._locked_blk_valid = None
        self._locked_remaining = 0
        self._locked_n_b = 0

    @staticmethod
    def _resolve_scalar(v: float | torch.Tensor) -> float:
        return float(v.item()) if isinstance(v, torch.Tensor) else float(v)

    @property
    def last_ivf_scanned_nodes(self) -> float:
        val = self._resolve_scalar(self._last_ivf_scanned_val)
        self._last_ivf_scanned_val = val
        return val

    @last_ivf_scanned_nodes.setter
    def last_ivf_scanned_nodes(self, v: float | torch.Tensor) -> None:
        self._last_ivf_scanned_val = v

    @property
    def last_unique_unfolded_tokens(self) -> float:
        val = self._resolve_scalar(self._last_unique_unfolded_val)
        self._last_unique_unfolded_val = val
        return val

    @last_unique_unfolded_tokens.setter
    def last_unique_unfolded_tokens(self, v: float | torch.Tensor) -> None:
        self._last_unique_unfolded_val = v

    @property
    def last_radar_pr_mean(self) -> float:
        val = self._resolve_scalar(self._last_radar_pr_val)
        self._last_radar_pr_val = val
        return val

    @last_radar_pr_mean.setter
    def last_radar_pr_mean(self, v: float | torch.Tensor) -> None:
        self._last_radar_pr_val = v

    @property
    def last_adaptive_k_mean(self) -> float:
        val = self._resolve_scalar(self._last_adaptive_k_val)
        self._last_adaptive_k_val = val
        return val

    @last_adaptive_k_mean.setter
    def last_adaptive_k_mean(self, v: float | torch.Tensor) -> None:
        self._last_adaptive_k_val = v

    def _rebuild_sub_bath_sums(self) -> None:
        """Deterministically recompute causal sub-block bath sums from stored sub-radar slabs."""
        if self.radar_sub_pre.buf is not None and self.radar_sub_pre.count > 0:
            self._sub_bath_sum_pre = (
                self.radar_sub_pre.buf[:, :, : self.radar_sub_pre.count, :]
                .float()
                .sum(dim=2, keepdim=True)
            )
        else:
            self._sub_bath_sum_pre = None
        if self.radar_sub_lab.buf is not None and self.radar_sub_lab.count > 0:
            self._sub_bath_sum_lab = (
                self.radar_sub_lab.buf[:, :, : self.radar_sub_lab.count, :]
                .float()
                .sum(dim=2, keepdim=True)
            )
        else:
            self._sub_bath_sum_lab = None

    def _rebuild_bath_sums(self) -> None:
        """Deterministically recompute causal bath sums from stored radar centroid slabs."""
        if self.radar_centroids_pre.buf is not None and self.radar_centroids_pre.count > 0:
            self._bath_sum_pre = (
                self.radar_centroids_pre.buf[:, :, : self.radar_centroids_pre.count, :]
                .float()
                .sum(dim=2, keepdim=True)
            )
        else:
            self._bath_sum_pre = None
        if self.radar_centroids_lab.buf is not None and self.radar_centroids_lab.count > 0:
            self._bath_sum_lab = (
                self.radar_centroids_lab.buf[:, :, : self.radar_centroids_lab.count, :]
                .float()
                .sum(dim=2, keepdim=True)
            )
        else:
            self._bath_sum_lab = None
        self._rebuild_sub_bath_sums()

    @property
    def num_archived_blocks(self) -> int:
        return max(len(self.cold_blocks), len(self.cold_blocks_pre))

    def get_seq_length(self) -> int:
        return self.total_tokens

    def get_max_length(self) -> int:
        return -1

    def get_max_cache_shape(self) -> int:
        return -1

    def get_hot_length(self) -> int:
        s_len = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        w_len = 0 if self.k_window is None else int(self.k_window.shape[2])
        return s_len + w_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return ``(kv_length, kv_offset)`` matching active hot KV + current query tokens."""
        return self.get_hot_length() + int(query_length), 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor | None = None) -> None:
        self.device = key_states.device
        self.is_initialized = True

    def _archive_blocks_batch(
        self,
        k_lab_all: torch.Tensor,
        v_all: torch.Tensor,
        k_pre_all: torch.Tensor,
        pos_all: torch.Tensor,
        n_blocks: int,
        *,
        mean_pos_list: list[float] | None = None,
    ) -> None:
        """Vectorized archive of ``n_blocks`` completed B-token blocks in one GPU pass."""
        B_blk = self.config.block_size
        B_batch, n_kv, T_ev, d_h = k_lab_all.shape
        assert T_ev == n_blocks * B_blk and n_blocks >= 1
        dev = k_lab_all.device
        ir_m = self.ir_mask.to(device=dev)
        backup_dev = torch.device("cpu") if self.config.offload_cold_to_cpu else dev

        # 1. Vectorized bit-packed cold shadow pack & append (zero duplicate cold K/V).
        rot_seed = int(self.config.cold_rotate_seed) + int(self.layer_idx) * 997
        if self.config.rebase_positions:
            self.cold_blocks_pre.append_blocks_batch(
                k_pre_all,
                v_all,
                block_size=B_blk,
                n_bits=self.cold_bits,
                group_size=self.config.kivi_group_size,
                offload_to_cpu=self.config.offload_cold_to_cpu,
                bit_pack=True,
                codec=self.config.cold_codec,
                rotate_seed=rot_seed,
            )
        else:
            self.cold_blocks.append_blocks_batch(
                k_lab_all,
                v_all,
                block_size=B_blk,
                n_bits=self.cold_bits,
                group_size=self.config.kivi_group_size,
                offload_to_cpu=self.config.offload_cold_to_cpu,
                bit_pack=True,
                codec=self.config.cold_codec,
                rotate_seed=rot_seed,
            )

        # 2. Vectorized clean 4-bit pre-RoPE IR centroids [B, n_kv, N, d_h]
        keep_inactive = bool(self.config.keep_inactive_radars)
        need_pre_centroid = keep_inactive or self.config.rebase_positions or self.config.index_mode == "ivf"
        need_lab_centroid = keep_inactive or (not self.config.rebase_positions)
        kp_b = k_pre_all.float().reshape(B_batch, n_kv, n_blocks, B_blk, d_h)
        kp_ir = torch.where(ir_m.view(1, 1, 1, 1, d_h), kp_b, torch.zeros_like(kp_b))
        norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c_pre = (kp_ir / norms).mean(dim=3) * norms.mean(dim=3)  # [B, n_kv, N, d_h]

        pre_dev = dev if (self.config.rebase_positions or self.config.index_mode == "ivf") else backup_dev
        lab_dev = dev if (not self.config.rebase_positions) else backup_dev
        if need_pre_centroid:
            c_pre_q = quantize_4bit_clean(c_pre, mask=ir_m, mode="nearest")
            self.radar_centroids_pre.append_batch(c_pre_q, target_device=pre_dev)
            c_pre_sum = c_pre_q.to(device=pre_dev, dtype=torch.float16).float().sum(dim=2, keepdim=True)
            self._bath_sum_pre = c_pre_sum if self._bath_sum_pre is None else (self._bath_sum_pre + c_pre_sum)

        if mean_pos_list is None:
            mp_t = pos_all.float().reshape(n_blocks, B_blk).mean(dim=1)
            mp_list = mp_t.tolist()
        else:
            mp_list = mean_pos_list
            mp_t = torch.tensor(mp_list, dtype=torch.float32)
        self.block_mean_pos.extend(mp_list)

        need_lab_env = self.use_ir_envelope and (keep_inactive or (not self.config.rebase_positions))
        cos_b = sin_b = None
        rot_d = 0
        if (need_lab_centroid or need_lab_env) and self.inv_freq is not None:
            cos_b, sin_b = rope_cos_sin(self.inv_freq.to(device=dev), mp_t.to(device=dev))
            rot_d = int(cos_b.shape[-1])
        if need_lab_centroid:
            if cos_b is not None and sin_b is not None:
                c_lab = apply_rope(c_pre, cos_b.view(1, 1, n_blocks, rot_d), sin_b.view(1, 1, n_blocks, rot_d))
            else:
                c_lab = c_pre
            c_lab_q = quantize_4bit_clean(c_lab, mask=ir_m, mode="nearest")
            self.radar_centroids_lab.append_batch(c_lab_q, target_device=lab_dev)
            c_lab_sum = c_lab_q.to(device=lab_dev, dtype=torch.float16).float().sum(dim=2, keepdim=True)
            self._bath_sum_lab = c_lab_sum if self._bath_sum_lab is None else (self._bath_sum_lab + c_lab_sum)

        # 2b. Optional sharper sub-block IR centroids (M_sub > 1 sub-centroids per block -> 4x higher SNR!)
        m_sub = int(self.config.radar_subblocks)
        if m_sub > 1:
            s_sub = B_blk // m_sub
            n_sub_tot = n_blocks * m_sub
            kp_sub = kp_ir.reshape(B_batch, n_kv, n_sub_tot, s_sub, d_h)
            snorms = kp_sub.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sc_pre = (kp_sub / snorms).mean(dim=3) * snorms.mean(dim=3)  # [B, n_kv, N*M, d_h]
            if need_pre_centroid:
                sc_pre_q = quantize_4bit_clean(sc_pre, mask=ir_m, mode="nearest")
                self.radar_sub_pre.append_batch(sc_pre_q, target_device=pre_dev)
                sc_pre_sum = sc_pre_q.to(device=pre_dev, dtype=torch.float16).float().sum(dim=2, keepdim=True)
                self._sub_bath_sum_pre = (
                    sc_pre_sum if self._sub_bath_sum_pre is None else (self._sub_bath_sum_pre + sc_pre_sum)
                )
            if need_lab_centroid:
                if self.inv_freq is not None:
                    sub_mp = pos_all.float().reshape(n_sub_tot, s_sub).mean(dim=1).to(device=dev)
                    cs_sub, sn_sub = rope_cos_sin(self.inv_freq.to(device=dev), sub_mp)
                    rd_s = int(cs_sub.shape[-1])
                    sc_lab = apply_rope(sc_pre, cs_sub.view(1, 1, n_sub_tot, rd_s), sn_sub.view(1, 1, n_sub_tot, rd_s))
                else:
                    sc_lab = sc_pre
                sc_lab_q = quantize_4bit_clean(sc_lab, mask=ir_m, mode="nearest")
                self.radar_sub_lab.append_batch(sc_lab_q, target_device=lab_dev)
                sc_lab_sum = sc_lab_q.to(device=lab_dev, dtype=torch.float16).float().sum(dim=2, keepdim=True)
                self._sub_bath_sum_lab = (
                    sc_lab_sum if self._sub_bath_sum_lab is None else (self._sub_bath_sum_lab + sc_lab_sum)
                )

        # 3. Vectorized Clean Pre-RoPE IR Bounding Envelope (content_ir_box or early lexical layers of depth_adaptive_ir)
        if self.use_ir_envelope:
            nb = self.envelope_bits
            if keep_inactive or self.config.rebase_positions:
                k_min_pre = quantize_nbit_clean(kp_ir.amin(dim=3), mask=ir_m, n_bits=nb, mode="floor")
                k_max_pre = quantize_nbit_clean(kp_ir.amax(dim=3), mask=ir_m, n_bits=nb, mode="ceil")
                env_pre_dev = dev if self.config.rebase_positions else backup_dev
                self.radar_box_min_pre.append_batch(k_min_pre, target_device=env_pre_dev)
                self.radar_box_max_pre.append_batch(k_max_pre, target_device=env_pre_dev)
            if need_lab_env:
                if cos_b is not None and sin_b is not None:
                    kp_ir_mp = apply_rope(
                        kp_ir,
                        cos_b.view(1, 1, n_blocks, 1, rot_d),
                        sin_b.view(1, 1, n_blocks, 1, rot_d),
                    )
                else:
                    kp_ir_mp = kp_ir
                k_min_lab = quantize_nbit_clean(kp_ir_mp.amin(dim=3), mask=ir_m, n_bits=nb, mode="floor")
                k_max_lab = quantize_nbit_clean(kp_ir_mp.amax(dim=3), mask=ir_m, n_bits=nb, mode="ceil")
                env_lab_dev = dev if (not self.config.rebase_positions) else backup_dev
                self.radar_box_min.append_batch(k_min_lab, target_device=env_lab_dev)
                self.radar_box_max.append_batch(k_max_lab, target_device=env_lab_dev)
        elif self.radar_mode == "content_ir_box":
            k_min_q = quantize_4bit_clean(kp_ir.amin(dim=3), mask=ir_m, mode="floor")
            k_max_q = quantize_4bit_clean(kp_ir.amax(dim=3), mask=ir_m, mode="ceil")
            self.radar_box_min.append_batch(k_min_q, target_device=dev)
            self.radar_box_max.append_batch(k_max_q, target_device=dev)

        self.archived_tokens += n_blocks * B_blk
        self.clear_decode_lock()

    def _archive_block(
        self,
        k_lab_blk: torch.Tensor,
        v_blk: torch.Tensor,
        k_pre_blk: torch.Tensor,
        pos_blk: torch.Tensor,
        *,
        mean_pos_override: float | None = None,
    ) -> None:
        """Archive one completed B-token block (delegates to vectorized ``_archive_blocks_batch``)."""
        self._archive_blocks_batch(
            k_lab_blk,
            v_blk,
            k_pre_blk,
            pos_blk,
            n_blocks=1,
            mean_pos_list=([float(mean_pos_override)] if mean_pos_override is not None else None),
        )

    def append_tokens(
        self,
        k_lab: torch.Tensor,
        v_raw: torch.Tensor,
        *,
        k_pre: torch.Tensor | None = None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Append new tokens ``[B, n_kv, L, d_h]`` and archive exited full blocks."""
        B_batch, n_kv, L_new, d_h = k_lab.shape
        dev = k_lab.device

        # Dense early-layer override: pre-allocated capacity-grown slab (eliminates O(T^2) torch.cat copies!)
        if self.is_dense_override:
            cur = 0 if self.k_window is None else int(self.k_window.shape[2])
            need = cur + L_new
            d_v = int(v_raw.shape[-1])
            if self._dense_k_buf is None or self._dense_v_buf is None or need > self._dense_cap:
                step = 256 if need <= 1024 else (1024 if need <= 4096 else 4096)
                new_cap = ((need + step - 1) // step) * step
                new_k = torch.empty((B_batch, n_kv, new_cap, d_h), dtype=k_lab.dtype, device=dev)
                new_v = torch.empty((B_batch, n_kv, new_cap, d_v), dtype=v_raw.dtype, device=dev)
                if cur > 0 and self.k_window is not None and self.v_window is not None:
                    new_k[:, :, :cur, :].copy_(self.k_window)
                    new_v[:, :, :cur, :].copy_(self.v_window)
                self._dense_k_buf = new_k
                self._dense_v_buf = new_v
                self._dense_cap = new_cap
            self._dense_k_buf[:, :, cur:need, :].copy_(k_lab)
            self._dense_v_buf[:, :, cur:need, :].copy_(v_raw)
            self.k_window = self._dense_k_buf[:, :, :need, :]
            self.v_window = self._dense_v_buf[:, :, :need, :]
            self.total_tokens += L_new
            return

        # Keep window_positions on CPU (<= 288 floats) so block mean_pos never triggers GPU->CPU stream sync!
        if positions is None:
            pos_cpu = torch.arange(
                self.total_tokens, self.total_tokens + L_new, device="cpu", dtype=torch.float32
            )
        else:
            pos_cpu = positions.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            if pos_cpu.numel() != L_new:
                pos_cpu = torch.arange(
                    self.total_tokens, self.total_tokens + L_new, device="cpu", dtype=torch.float32
                )

        if k_pre is None:
            if cos is not None and sin is not None:
                c = cos.to(device=dev, dtype=k_lab.dtype)
                s = sin.to(device=dev, dtype=k_lab.dtype)
                while c.ndim < 4:
                    c = c.unsqueeze(1)
                    s = s.unsqueeze(1)
                k_pre = invert_rope(k_lab, c, s)
            elif self.inv_freq is not None:
                c, s = rope_cos_sin(self.inv_freq.to(device=dev), pos_cpu.to(device=dev))
                rot_d = int(c.shape[-1])
                k_pre = invert_rope(k_lab.float(), c.view(1, 1, L_new, rot_d), s.view(1, 1, L_new, rot_d)).to(k_lab.dtype)
            else:
                k_pre = k_lab

        # 1. Fill sinks [0..S) first
        S = self.config.sink_tokens
        cur_s = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        rem_start = 0
        if cur_s < S:
            take = min(S - cur_s, L_new)
            # Clone small persistent sink slices so they never pin oversized prefill backing storage
            ks_new = k_lab[:, :, :take, :].contiguous().clone()
            vs_new = v_raw[:, :, :take, :].contiguous().clone()
            ksp_new = k_pre[:, :, :take, :].contiguous().clone()
            if self.k_sink is None:
                self.k_sink, self.v_sink, self.k_sink_pre = ks_new, vs_new, ksp_new
            else:
                self.k_sink = torch.cat([self.k_sink, ks_new], dim=2)
                self.v_sink = torch.cat([self.v_sink, vs_new], dim=2)
                self.k_sink_pre = torch.cat([self.k_sink_pre, ksp_new], dim=2)
            rem_start = take

        # 2. Append remainder to exact sliding window
        if rem_start < L_new:
            kw_n = k_lab[:, :, rem_start:, :]
            vw_n = v_raw[:, :, rem_start:, :]
            kwp_n = k_pre[:, :, rem_start:, :]
            pw_n = pos_cpu[rem_start:]
            if self.k_window is None:
                self.k_window = kw_n.contiguous().clone()
                self.v_window = vw_n.contiguous().clone()
                self.k_window_pre = kwp_n.contiguous().clone()
                self.window_positions = pw_n.contiguous().clone()
            else:
                self.k_window = torch.cat([self.k_window, kw_n], dim=2)
                self.v_window = torch.cat([self.v_window, vw_n], dim=2)
                self.k_window_pre = torch.cat([self.k_window_pre, kwp_n], dim=2)
                assert self.window_positions is not None
                self.window_positions = torch.cat([self.window_positions, pw_n], dim=0)

        self.total_tokens += L_new

        # 3. Evict complete B-token blocks past sliding window W (global non-dense layers only)
        if self.is_global and (not self.is_dense_override) and self.k_window is not None:
            B_blk = self.config.block_size
            W = self.config.window_size
            w_len = int(self.k_window.shape[2])
            if w_len >= W + B_blk:
                n_evict_blocks = (w_len - W) // B_blk
                evict_toks = n_evict_blocks * B_blk
                assert self.v_window is not None and self.k_window_pre is not None and self.window_positions is not None
                mean_pos_list = (
                    self.window_positions[:evict_toks].float().reshape(n_evict_blocks, B_blk).mean(dim=1).tolist()
                )
                self._archive_blocks_batch(
                    self.k_window[:, :, :evict_toks, :],
                    self.v_window[:, :, :evict_toks, :],
                    self.k_window_pre[:, :, :evict_toks, :],
                    self.window_positions[:evict_toks],
                    n_blocks=n_evict_blocks,
                    mean_pos_list=mean_pos_list,
                )
                self.k_window = self.k_window[:, :, evict_toks:, :].contiguous().clone()
                self.v_window = self.v_window[:, :, evict_toks:, :].contiguous().clone()
                self.k_window_pre = self.k_window_pre[:, :, evict_toks:, :].contiguous().clone()
                self.window_positions = self.window_positions[evict_toks:].contiguous().clone()

    def active_cold_arena(self, *, content_frame: bool = False) -> PackedKIVIArena:
        return self.cold_blocks_pre if (content_frame or len(self.cold_blocks) == 0) else self.cold_blocks

    @staticmethod
    def _ivf_anchor_for(n_b: int, n_clusters: int) -> int:
        """Deterministic geometric-doubling centroid anchor <= n_b (exact parity across stream & reload)."""
        base = int(n_clusters) + 1
        ratio = max(1, n_b // base)
        return base * (1 << (ratio.bit_length() - 1))

    def _ensure_ivf(self, device: torch.device) -> list[SphericalIVFIndex] | None:
        if self.config.index_mode != "ivf":
            return None
        n_b = self.num_archived_blocks
        if n_b <= self.config.ivf_clusters:
            return None
        m_sub = int(self.config.radar_subblocks)
        use_sub = m_sub > 1 and len(self.radar_sub_pre) == n_b * m_sub
        if use_sub:
            c_all = self.radar_sub_pre.as_tensor(device, dtype=torch.float32)  # [B, n_kv, N_b * m_sub, d_h]
        else:
            m_sub = 1
            c_all = self.radar_centroids_pre.as_tensor(device, dtype=torch.float32)  # [B, n_kv, N_b, d_h]
        B_b = int(c_all.shape[0])
        anchor = self._ivf_anchor_for(n_b, self.config.ivf_clusters)
        ir_m = self.ir_mask.to(device=device)
        center_ivf = self.config.radar_center_bath != "none"

        if (
            self._ivf_index is not None
            and len(self._ivf_index) == B_b
            and self._ivf_anchor_blocks == anchor
            and self._ivf_built_blocks <= n_b
            and self._ivf_index[0].subblocks_per_block == m_sub
            and ((self._ivf_index[0].bath_mean is not None) == center_ivf)
        ):
            if self._ivf_built_blocks < n_b:
                s0 = self._ivf_built_blocks * m_sub
                s1 = n_b * m_sub
                for bi in range(B_b):
                    self._ivf_index[bi].extend_blocks(c_all[bi, :, s0:s1, :][:, :, ir_m])
                self._ivf_built_blocks = n_b
            return self._ivf_index

        self._ivf_index = [
            SphericalIVFIndex.build(
                c_all[bi, :, :, ir_m],
                num_clusters=self.config.ivf_clusters,
                n_iters=10,
                anchor_blocks=anchor,
                subblocks_per_block=m_sub,
                center_bath=center_ivf,
            )
            for bi in range(B_b)
        ]
        self._ivf_anchor_blocks = anchor
        self._ivf_built_blocks = n_b
        return self._ivf_index

    def select_blocks_adaptive(
        self,
        q_lab: torch.Tensor,
        *,
        q_pre: torch.Tensor | None = None,
        scaling: float = 1.0,
        k_unfold: int | None = None,
        allow_adaptive: bool | None = None,
        max_blocks_per_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score archived blocks using the audited radar and optionally widen ``k`` via Participation Ratio.

        Returns ``(top_blk, blk_valid)`` where ``top_blk`` has shape ``[B, n_kv, L_q, k_slice]``
        and ``blk_valid`` is either ``None`` (fixed ``k_unfold``) or a per-``(b, h, q, rank)``
        boolean mask of shape ``[B, n_kv, L_q, k_slice]`` ensuring exact causal prefix and batch
        independence whenever ``adaptive_k_max > k_unfold`` or ``max_blocks_per_q`` is set.
        """
        n_b = self.num_archived_blocks
        B_batch, n_q, L_q, d_h = q_lab.shape
        dev = q_lab.device
        n_kv = int(self.radar_centroids_pre.buf.shape[1]) if self.radar_centroids_pre.buf is not None else int(
            self.radar_centroids_lab.buf.shape[1]  # type: ignore[union-attr]
        )
        n_groups = max(1, n_q // n_kv)
        k_req = self.base_k_unfold if k_unfold is None else int(k_unfold)
        k_eff = min(k_req, n_b)

        if k_eff == 0:
            self.last_radar_pr_mean = 0.0
            self.last_adaptive_k_mean = 0.0
            self.last_adaptive_k_max = 0
            if self._capture_diag_scores:
                self._last_diag_blk_score = None
            return torch.empty((B_batch, n_kv, L_q, 0), dtype=torch.long, device=dev), None
        if k_eff >= n_b and not self._capture_diag_scores:
            self.last_radar_pr_mean = float(n_b)
            self.last_adaptive_k_mean = float(n_b)
            self.last_adaptive_k_max = n_b
            idx = torch.arange(n_b, device=dev, dtype=torch.long).view(1, 1, 1, n_b).expand(B_batch, n_kv, L_q, n_b).contiguous()
            if max_blocks_per_q is not None:
                mb = max_blocks_per_q.to(device=dev, dtype=torch.long).view(1, 1, L_q, 1)
                return idx, (idx < mb)
            return idx, None

        if allow_adaptive is None:
            adapt_on = (
                k_unfold is None
                and int(self.config.adaptive_k_max) > k_req
                and (bool(self.config.adaptive_k_prefill) or L_q == 1)
            )
        else:
            adapt_on = bool(allow_adaptive) and k_unfold is None and int(self.config.adaptive_k_max) > k_req
        k_cap = min(max(k_req, int(self.config.adaptive_k_max)) if adapt_on else k_req, n_b)

        # Use native FP16 TensorCore GEMM on CUDA for radar search; FP32 on CPU/MPS
        rad_dt = torch.float16 if dev.type == "cuda" else torch.float32
        q_lab_g = q_lab.to(dtype=rad_dt).reshape(B_batch, n_kv, n_groups, L_q, d_h)
        q_pre_g = q_pre.to(dtype=rad_dt).reshape(B_batch, n_kv, n_groups, L_q, d_h) if q_pre is not None else q_lab_g

        use_env_active = self.use_ir_envelope and (
            (self.config.rebase_positions and len(self.radar_box_min_pre) == n_b)
            or ((not self.config.rebase_positions) and len(self.radar_box_min) == n_b)
        )
        if self.radar_mode == "exact_oracle":
            arena = self.active_cold_arena(content_frame=self.config.rebase_positions)
            scores_list = []
            q_use_f = (q_pre_g if self.config.rebase_positions else q_lab_g).float()
            for bi in range(n_b):
                k_b, _ = unpack_kivi_groupwise(arena[bi], device=dev, dtype=torch.float32)
                sc_b = torch.einsum("bhgld,bhtd->bhglt", q_use_f, k_b) * scaling
                scores_list.append(sc_b.amax(dim=(2, 4)))
            blk_score = torch.stack(scores_list, dim=-1)
        elif use_env_active:
            if self.config.rebase_positions and len(self.radar_box_min_pre) == n_b:
                k_min = self.radar_box_min_pre.as_tensor(dev, dtype=rad_dt)
                k_max = self.radar_box_max_pre.as_tensor(dev, dtype=rad_dt)
                q_use = q_pre_g
            else:
                k_min = self.radar_box_min.as_tensor(dev, dtype=rad_dt)
                k_max = self.radar_box_max.as_tensor(dev, dtype=rad_dt)
                q_use = q_lab_g
            qp = F.relu(q_use).reshape(B_batch, n_kv, n_groups * L_q, d_h)
            qn = q_use.reshape(B_batch, n_kv, n_groups * L_q, d_h) - qp
            blk_score = (
                (torch.matmul(qp, k_max.transpose(-2, -1)) + torch.matmul(qn, k_min.transpose(-2, -1)))
                .float()
                .reshape(B_batch, n_kv, n_groups, L_q, n_b)
                * scaling
            ).amax(dim=2)
        elif self.radar_mode == "content_ir_box" and len(self.radar_box_min) == n_b:
            k_min = self.radar_box_min.as_tensor(dev, dtype=rad_dt)
            k_max = self.radar_box_max.as_tensor(dev, dtype=rad_dt)
            qp = F.relu(q_pre_g).reshape(B_batch, n_kv, n_groups * L_q, d_h)
            qn = q_pre_g.reshape(B_batch, n_kv, n_groups * L_q, d_h) - qp
            blk_score = (
                (torch.matmul(qp, k_max.transpose(-2, -1)) + torch.matmul(qn, k_min.transpose(-2, -1)))
                .float()
                .reshape(B_batch, n_kv, n_groups, L_q, n_b)
                * scaling
            ).amax(dim=2)
        else:
            m_sub = int(self.config.radar_subblocks)
            use_sub = m_sub > 1 and (
                (self.config.rebase_positions and len(self.radar_sub_pre) == n_b * m_sub)
                or ((not self.config.rebase_positions) and len(self.radar_sub_lab) == n_b * m_sub)
            )
            if use_sub:
                n_rad = n_b * m_sub
                if self.config.rebase_positions:
                    rad = self.radar_sub_pre.as_tensor(dev, dtype=rad_dt)
                    q_flat = q_pre_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                    bath_sum = self._sub_bath_sum_pre
                else:
                    rad = self.radar_sub_lab.as_tensor(dev, dtype=rad_dt)
                    q_flat = q_lab_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                    bath_sum = self._sub_bath_sum_lab
            else:
                m_sub = 1
                n_rad = n_b
                if self.config.rebase_positions:
                    rad = self.radar_centroids_pre.as_tensor(dev, dtype=rad_dt)
                    q_flat = q_pre_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                    bath_sum = self._bath_sum_pre
                else:
                    rad = self.radar_centroids_lab.as_tensor(dev, dtype=rad_dt)
                    q_flat = q_lab_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                    bath_sum = self._bath_sum_lab

            center_mode = self.config.radar_center_bath
            if center_mode != "none" and bath_sum is not None:
                mu = bath_sum.to(device=dev, dtype=torch.float32) / float(n_rad)
                if center_mode == "schur_proj":
                    # O(D)-equivariant Rank-1 Schur cone suppression: P_perp(c_b) = c_b - (c_b . mu_hat) mu_hat
                    mu_hat = F.normalize(mu, dim=-1, eps=1e-6)  # [B, n_kv, 1, d_h]
                    raw_dots = torch.matmul(q_flat, rad.transpose(-2, -1)).float()  # [B, n_kv, G*L, n_rad]
                    q_proj = torch.matmul(q_flat.float(), mu_hat.transpose(-2, -1))  # [B, n_kv, G*L, 1]
                    c_proj = (rad.float() * mu_hat).sum(dim=-1).unsqueeze(2)         # [B, n_kv, 1, n_rad]
                    raw_sc = (raw_dots - q_proj * c_proj) * scaling
                else:
                    # "unit_centered": exact FoldCoreArchive centered_only isotropic sphere projection
                    rad_c = F.normalize(rad.float() - mu, dim=-1, eps=1e-6).to(dtype=rad_dt)
                    raw_sc = torch.matmul(q_flat, rad_c.transpose(-2, -1)).float() * scaling
            else:
                raw_sc = torch.matmul(q_flat, rad.transpose(-2, -1)).float() * scaling

            if m_sub > 1:
                blk_score = raw_sc.reshape(B_batch, n_kv, n_groups, L_q, n_b, m_sub).amax(dim=(2, 5))
            else:
                blk_score = raw_sc.reshape(B_batch, n_kv, n_groups, L_q, n_b).amax(dim=2)

        ivf_list = self._ensure_ivf(dev)
        if ivf_list is not None and len(ivf_list) == B_batch:
            ir_m = self.ir_mask.to(device=dev)
            cand_masks = []
            for bi in range(B_batch):
                cm_b, _ = ivf_list[bi].probe(q_pre_g[bi, :, :, :, ir_m].float(), n_probe=self.config.ivf_nprobe)
                cand_masks.append(cm_b)
            cand_mask = torch.stack(cand_masks, dim=0)  # [B, n_kv, L_q, n_b]
            # Per-(b, h, q) sufficiency fallback guarantees strict causal prefix & batch independence!
            cand_counts = cand_mask.sum(dim=-1, keepdim=True)  # [B, n_kv, L_q, 1]
            has_enough = cand_counts >= k_cap
            masked = blk_score.masked_fill(~cand_mask, float("-inf"))
            blk_score = torch.where(has_enough, masked, blk_score)
            n_clusters = float(ivf_list[0].num_clusters)
            # Logical IVF candidate count (note: current PyTorch prototype applies cand_mask over dense GEMM scores)
            eff_scanned = torch.where(
                has_enough.squeeze(-1),
                n_clusters + cand_counts.squeeze(-1).float(),
                torch.full((B_batch, n_kv, L_q), float(n_b), device=dev),
            )
            self._last_ivf_scanned_val = eff_scanned.mean().detach()
        else:
            self._last_ivf_scanned_val = float(n_b)

        if max_blocks_per_q is not None:
            mb_q = max_blocks_per_q.to(device=dev, dtype=torch.long).view(1, 1, L_q, 1)
            blk_idx_all = torch.arange(n_b, device=dev, dtype=torch.long).view(1, 1, 1, n_b)
            blk_score = blk_score.masked_fill(blk_idx_all >= mb_q, float("-inf"))
        else:
            mb_q = None

        if self.config.rebase_sync_heads and n_kv > 1:
            # Layer-synchronized shared virtual page chart: zero cross-head virtual-distance mismatch!
            if self.config.rebase_sync_mode == "zscore":
                # Dimensionless per-KV-head SNR standardization over finite candidate blocks before fusion
                # prevents high-norm non-retrieval heads from drowning out quiet induction/retrieval heads.
                fin_h = torch.isfinite(blk_score)
                cnt_h = fin_h.sum(dim=-1, keepdim=True).clamp_min(1).float()
                safe_h = torch.where(fin_h, blk_score, torch.zeros_like(blk_score))
                mean_h = safe_h.sum(dim=-1, keepdim=True) / cnt_h
                var_h = (
                    torch.where(fin_h, (blk_score - mean_h).pow(2), torch.zeros_like(blk_score)).sum(dim=-1, keepdim=True)
                    / cnt_h
                )
                std_h = var_h.sqrt().clamp_min(1e-6)
                z_h = torch.where(fin_h, (blk_score - mean_h) / std_h, torch.full_like(blk_score, float("-inf")))
                blk_score = z_h.amax(dim=1, keepdim=True).expand(B_batch, n_kv, L_q, n_b)
            else:
                blk_score = blk_score.amax(dim=1, keepdim=True).expand(B_batch, n_kv, L_q, n_b)

        if self._capture_diag_scores:
            self._last_diag_blk_score = blk_score[0, :, -1, :].detach()

        top_vals, top_blk = torch.topk(blk_score, k=k_cap, dim=-1)
        if adapt_on and k_cap > k_eff:
            # Pure Coherence Participation Ratio PR(p) = 1 / sum(p^2) in [1, k_cap] per (b, h, q)
            if self.config.adaptive_k_calibrate == "std":
                fin = torch.isfinite(blk_score)
                cnt = fin.sum(dim=-1, keepdim=True).clamp_min(1).float()
                safe_s = torch.where(fin, blk_score, torch.zeros_like(blk_score))
                mean_s = safe_s.sum(dim=-1, keepdim=True) / cnt
                var_s = (torch.where(fin, (blk_score - mean_s).pow(2), torch.zeros_like(blk_score)).sum(dim=-1, keepdim=True) / cnt)
                temp_eff = (float(self.config.adaptive_k_temp) * var_s.sqrt()).clamp_min(1e-4)
                shifted = (top_vals - top_vals[..., :1]) / temp_eff
            else:
                shifted = (top_vals - top_vals[..., :1]) / float(self.config.adaptive_k_temp)
            probs = F.softmax(shifted, dim=-1)
            pr = 1.0 / (probs * probs).sum(dim=-1).clamp_min(1e-12)  # [B, n_kv, L_q]
            k_per_q = torch.ceil(pr * float(self.config.adaptive_k_pr_gain)).to(torch.long).clamp(min=k_eff, max=k_cap)
            if mb_q is not None:
                k_per_q = torch.minimum(k_per_q, mb_q.squeeze(-1).expand_as(k_per_q))
            k_slice = int(k_per_q.max().item())
            top_blk = top_blk[..., :k_slice]
            rank_idx = torch.arange(k_slice, device=dev, dtype=torch.long).view(1, 1, 1, k_slice)
            blk_valid: torch.Tensor | None = rank_idx < k_per_q.unsqueeze(-1)
            self._last_radar_pr_val = pr.mean().detach()
            self._last_adaptive_k_val = k_per_q.float().mean().detach()
            self.last_adaptive_k_max = k_slice
            if self.config.rebase_positions:
                # Sort ONLY valid blocks chronologically at the front; keep masked tail invalid.
                sort_key = torch.where(blk_valid, top_blk, torch.full_like(top_blk, n_b + 1))
                sorted_key, _ = torch.sort(sort_key, dim=-1)
                blk_valid = sorted_key < n_b
                top_blk = sorted_key.clamp(0, n_b - 1)
            return top_blk, blk_valid

        self._last_radar_pr_val = 0.0
        self._last_adaptive_k_val = float(k_eff)
        self.last_adaptive_k_max = k_eff
        if mb_q is not None:
            rank_idx = torch.arange(k_cap, device=dev, dtype=torch.long).view(1, 1, 1, k_cap)
            blk_valid_mb = (rank_idx < mb_q) & torch.isfinite(top_vals)
            if self.config.rebase_positions:
                sort_key = torch.where(blk_valid_mb, top_blk, torch.full_like(top_blk, n_b + 1))
                sorted_key, _ = torch.sort(sort_key, dim=-1)
                blk_valid_mb = sorted_key < n_b
                top_blk = sorted_key.clamp(0, n_b - 1)
            return top_blk, blk_valid_mb
        if self.config.rebase_positions:
            top_blk = top_blk.sort(dim=-1).values
        return top_blk, None

    def select_blocks(
        self,
        q_lab: torch.Tensor,
        *,
        q_pre: torch.Tensor | None = None,
        scaling: float = 1.0,
        k_unfold: int | None = None,
    ) -> torch.Tensor:
        """Score archived blocks using the audited radar and return fixed-k valid block indices.

        For heterogeneous Participation-Ratio adaptive page widening (which requires a per-query
        ``blk_valid`` mask), call :meth:`select_blocks_adaptive` directly.
        """
        top_blk, _ = self.select_blocks_adaptive(
            q_lab, q_pre=q_pre, scaling=scaling, k_unfold=k_unfold, allow_adaptive=False
        )
        return top_blk

    def build_token_gather_indices(
        self,
        top_blk: torch.Tensor,
        *,
        halo: int = 0,
        blk_valid: torch.Tensor | None = None,
        blocks_sorted: bool = False,
        max_blocks_per_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ascending deduplicated ``(blk_ids, in_blk, keep_mask)`` of shape ``[B, n_kv, L_q, U]``."""
        B_batch, n_kv, L_q, k_eff = top_blk.shape
        dev = top_blk.device
        B_blk = self.config.block_size
        n_b = self.num_archived_blocks
        n_arch = n_b * B_blk

        if k_eff == 0 or n_b == 0:
            empty_i = torch.empty((B_batch, n_kv, L_q, 0), dtype=torch.long, device=dev)
            empty_b = torch.empty((B_batch, n_kv, L_q, 0), dtype=torch.bool, device=dev)
            self._last_unique_unfolded_val = 0.0
            return empty_i, empty_i, empty_b

        if halo <= 0:
            offsets = torch.arange(B_blk, device=dev, dtype=torch.long)
            blk_ids = top_blk.unsqueeze(-1).expand(B_batch, n_kv, L_q, k_eff, B_blk).reshape(B_batch, n_kv, L_q, k_eff * B_blk)
            in_blk = offsets.view(1, 1, 1, 1, B_blk).expand(B_batch, n_kv, L_q, k_eff, B_blk).reshape(B_batch, n_kv, L_q, k_eff * B_blk)
            if blk_valid is None:
                keep = torch.ones((B_batch, n_kv, L_q, k_eff * B_blk), dtype=torch.bool, device=dev)
                self._last_unique_unfolded_val = float(k_eff * B_blk)
            else:
                keep = blk_valid.unsqueeze(-1).expand(B_batch, n_kv, L_q, k_eff, B_blk).reshape(B_batch, n_kv, L_q, k_eff * B_blk)
                self._last_unique_unfolded_val = keep.float().sum(dim=-1).mean().detach()
            return blk_ids, in_blk, keep

        h_eff = min(int(halo), B_blk)
        span = B_blk + 2 * h_eff
        offsets = torch.arange(-h_eff, B_blk + h_eff, device=dev, dtype=torch.long)
        pos = top_blk.unsqueeze(-1) * B_blk + offsets.view(1, 1, 1, 1, span)
        if max_blocks_per_q is not None:
            n_arch_q = (max_blocks_per_q.to(device=dev, dtype=torch.long) * B_blk).view(1, 1, L_q, 1, 1)
            valid = (pos >= 0) & (pos < n_arch_q)
        else:
            valid = (pos >= 0) & (pos < n_arch)
        if blk_valid is not None:
            valid = valid & blk_valid.unsqueeze(-1)

        # Fast O(k) zero-sort path: requires strictly distinct ascending valid block IDs
        # (with any False entries of blk_valid strictly at the trailing suffix, as produced by
        # sorted topk) and 2*h_eff <= B_blk. Under that contract, overlaps can ONLY occur
        # between immediately adjacent valid block IDs (blk[j] == blk[j-1] + 1), eliminating
        # large int64 radix-sorts with bit-exact ascending equivalence to torch.sort.
        if blocks_sorted and (2 * h_eff <= B_blk):
            if k_eff > 1:
                is_adj = torch.zeros((B_batch, n_kv, L_q, k_eff), dtype=torch.bool, device=dev)
                prev_adj = top_blk[..., 1:] == (top_blk[..., :-1] + 1)
                if blk_valid is not None:
                    prev_adj = prev_adj & blk_valid[..., :-1] & blk_valid[..., 1:]
                is_adj[..., 1:] = prev_adj
                overlap_off = offsets < h_eff  # offsets in [-h_eff .. h_eff - 1] already covered by blk[j-1]
                valid = valid & ~(is_adj.unsqueeze(-1) & overlap_off.view(1, 1, 1, 1, span))
            keep = valid.reshape(B_batch, n_kv, L_q, k_eff * span)
            safe_pos = pos.reshape(B_batch, n_kv, L_q, k_eff * span).clamp(0, n_arch - 1)
            blk_ids = safe_pos // B_blk
            in_blk = safe_pos % B_blk
            self._last_unique_unfolded_val = keep.float().sum(dim=-1).mean().detach()
            return blk_ids, in_blk, keep

        pos_flat = pos.reshape(B_batch, n_kv, L_q, k_eff * span)
        valid_flat = valid.reshape(B_batch, n_kv, L_q, k_eff * span)

        sort_key = torch.where(valid_flat, pos_flat, torch.full_like(pos_flat, n_arch + 1))
        sorted_pos, _ = torch.sort(sort_key, dim=-1)
        is_valid = sorted_pos < n_arch
        is_dup = torch.zeros_like(is_valid)
        is_dup[..., 1:] = (sorted_pos[..., 1:] == sorted_pos[..., :-1]) & is_valid[..., 1:]
        keep = is_valid & (~is_dup)

        safe_pos = sorted_pos.clamp(0, n_arch - 1)
        blk_ids = safe_pos // B_blk
        in_blk = safe_pos % B_blk
        self._last_unique_unfolded_val = keep.float().sum(dim=-1).mean().detach()
        return blk_ids, in_blk, keep

    @torch.no_grad()
    def _window_block_pre_ir_centroids(
        self,
        *,
        device: torch.device,
        m_sub: int,
    ) -> tuple[torch.Tensor | None, int]:
        """Compute clean pre-RoPE IR (sub-)block centroids for trailing ``k_window_pre`` chunks.

        Returns ``(win_rad [B, n_kv, n_win_blks * m_sub, d_h] fp32, n_win_blks)`` without mutating state.
        """
        if self.k_window_pre is None or int(self.k_window_pre.shape[2]) == 0:
            return None, 0
        B_blk = int(self.config.block_size)
        kw = self.k_window_pre.detach().to(device=device, dtype=torch.float32)
        B_b, n_kv, w_len, d_h = kw.shape
        ir_m = self.ir_mask.to(device=device).view(1, 1, 1, d_h)
        kw_ir = torch.where(ir_m, kw, torch.zeros_like(kw))
        n_win = (w_len + B_blk - 1) // B_blk
        s_sub = max(1, B_blk // max(1, m_sub))
        out_list: list[torch.Tensor] = []
        for wi in range(n_win):
            t0 = wi * B_blk
            t1 = min(w_len, t0 + B_blk)
            seg = kw_ir[:, :, t0:t1, :]  # [B, n_kv, seg_len, d_h]
            seg_len = int(seg.shape[2])
            for si in range(m_sub):
                u0 = si * s_sub
                u1 = min(seg_len, u0 + s_sub)
                if u0 < seg_len and u1 > u0:
                    sub = seg[:, :, u0:u1, :]
                    norms = sub.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    c = (sub / norms).mean(dim=2, keepdim=True) * norms.mean(dim=2, keepdim=True)
                else:
                    # Tail sub-slot of a partial final window block: repeat last valid sub-centroid
                    c = out_list[-1] if out_list else torch.zeros((B_b, n_kv, 1, d_h), device=device, dtype=torch.float32)
                out_list.append(c)
        return torch.cat(out_list, dim=2), n_win

    @torch.no_grad()
    def score_probe_blocks(
        self,
        q_pre: torch.Tensor,
        *,
        scaling: float = 1.0,
        include_window: bool = True,
        center_bath: str = "unit_centered",
    ) -> tuple[torch.Tensor, int, int]:
        """Read-only per-query-head Pre-RoPE IR radar scoring across archived (+ optional window) blocks.

        Strictly zero-mutation: never modifies archive slabs, bath sums, IVF state, or decode locks.
        Returns ``(scores [B, n_q, L_p, n_tot] fp32, n_archived_blocks, n_window_blocks)``.
        """
        if self.is_dense_override or not self.is_global:
            B_b, n_q, L_p, _ = q_pre.shape
            return torch.empty((B_b, n_q, L_p, 0), device=q_pre.device, dtype=torch.float32), 0, 0

        B_b, n_q, L_p, d_h = q_pre.shape
        dev = q_pre.device
        n_b = self.num_archived_blocks
        m_sub_cfg = int(self.config.radar_subblocks)

        arch_rad: torch.Tensor | None = None
        m_sub = 1
        if n_b > 0:
            if m_sub_cfg > 1 and len(self.radar_sub_pre) == n_b * m_sub_cfg:
                arch_rad = self.radar_sub_pre.as_tensor(dev, dtype=torch.float32)
                m_sub = m_sub_cfg
            elif len(self.radar_centroids_pre) == n_b:
                arch_rad = self.radar_centroids_pre.as_tensor(dev, dtype=torch.float32)
                m_sub = 1
            elif m_sub_cfg > 1 and len(self.radar_sub_lab) == n_b * m_sub_cfg:
                arch_rad = self.radar_sub_lab.as_tensor(dev, dtype=torch.float32)
                m_sub = m_sub_cfg
            elif len(self.radar_centroids_lab) == n_b:
                arch_rad = self.radar_centroids_lab.as_tensor(dev, dtype=torch.float32)
                m_sub = 1
        else:
            m_sub = m_sub_cfg

        win_rad: torch.Tensor | None = None
        n_win = 0
        if include_window:
            win_rad, n_win = self._window_block_pre_ir_centroids(device=dev, m_sub=m_sub)

        if arch_rad is None and win_rad is None:
            return torch.empty((B_b, n_q, L_p, 0), device=dev, dtype=torch.float32), 0, 0
        if arch_rad is not None and win_rad is not None:
            rad = torch.cat([arch_rad, win_rad], dim=2)
        else:
            rad = arch_rad if arch_rad is not None else win_rad
            assert rad is not None

        n_tot = n_b + n_win
        n_kv = int(rad.shape[1])
        n_groups = max(1, n_q // n_kv)

        # Apply strictly read-only bath centering on IR coordinates
        ir_m = self.ir_mask.to(device=dev).view(1, 1, 1, d_h)
        rad_ir = torch.where(ir_m, rad, torch.zeros_like(rad))
        if center_bath == "unit_centered" and rad_ir.shape[2] > 1:
            mu = rad_ir.mean(dim=2, keepdim=True)
            rad_eff = F.normalize(rad_ir - mu, dim=-1, eps=1e-6)
        elif center_bath == "schur_proj" and rad_ir.shape[2] > 1:
            mu_hat = F.normalize(rad_ir.mean(dim=2, keepdim=True), dim=-1, eps=1e-6)
            rad_eff = rad_ir - (rad_ir * mu_hat).sum(dim=-1, keepdim=True) * mu_hat
        else:
            rad_eff = rad_ir

        q_ir = torch.where(ir_m, q_pre.float(), torch.zeros_like(q_pre, dtype=torch.float32))
        q_g = q_ir.reshape(B_b, n_kv, n_groups * L_p, d_h)
        if dev.type == "cuda":
            raw_sc = torch.matmul(q_g.half(), rad_eff.half().transpose(-2, -1)).float() * float(scaling)
        else:
            raw_sc = torch.matmul(q_g, rad_eff.transpose(-2, -1)) * float(scaling)

        if m_sub > 1:
            sc_blk = raw_sc.reshape(B_b, n_kv, n_groups, L_p, n_tot, m_sub).amax(dim=5)
        else:
            sc_blk = raw_sc.reshape(B_b, n_kv, n_groups, L_p, n_tot)
        return sc_blk.reshape(B_b, n_q, L_p, n_tot), n_b, n_win

    @torch.no_grad()
    def score_probe_keys(
        self,
        k_pre: torch.Tensor,
        *,
        include_window: bool = True,
        center_bath: str = "unit_centered",
    ) -> tuple[torch.Tensor, int, int]:
        """Read-only symmetric Pre-RoPE IR entity-key resonance across archived (+ optional window) blocks.

        Projects both the probe keys ``k_pre [B, n_kv, L_p, d_h]`` and archived IR (sub-)block centroids
        onto the same bath-centered Pre-RoPE IR hypersphere, capturing exact entity-identity matches
        across declarative multi-hop clauses without mutating any cache state.
        Returns ``(scores [B, n_kv, L_p, n_tot] fp32, n_archived_blocks, n_window_blocks)``.
        """
        if self.is_dense_override or not self.is_global:
            B_b, n_kv, L_p, _ = k_pre.shape
            return torch.empty((B_b, n_kv, L_p, 0), device=k_pre.device, dtype=torch.float32), 0, 0

        B_b, n_kv, L_p, d_h = k_pre.shape
        dev = k_pre.device
        n_b = self.num_archived_blocks
        m_sub_cfg = int(self.config.radar_subblocks)

        arch_rad: torch.Tensor | None = None
        m_sub = 1
        if n_b > 0:
            if m_sub_cfg > 1 and len(self.radar_sub_pre) == n_b * m_sub_cfg:
                arch_rad = self.radar_sub_pre.as_tensor(dev, dtype=torch.float32)
                m_sub = m_sub_cfg
            elif len(self.radar_centroids_pre) == n_b:
                arch_rad = self.radar_centroids_pre.as_tensor(dev, dtype=torch.float32)
                m_sub = 1
            elif m_sub_cfg > 1 and len(self.radar_sub_lab) == n_b * m_sub_cfg:
                arch_rad = self.radar_sub_lab.as_tensor(dev, dtype=torch.float32)
                m_sub = m_sub_cfg
            elif len(self.radar_centroids_lab) == n_b:
                arch_rad = self.radar_centroids_lab.as_tensor(dev, dtype=torch.float32)
                m_sub = 1
        else:
            m_sub = m_sub_cfg

        win_rad: torch.Tensor | None = None
        n_win = 0
        if include_window:
            win_rad, n_win = self._window_block_pre_ir_centroids(device=dev, m_sub=m_sub)

        if arch_rad is None and win_rad is None:
            return torch.empty((B_b, n_kv, L_p, 0), device=dev, dtype=torch.float32), 0, 0
        if arch_rad is not None and win_rad is not None:
            rad = torch.cat([arch_rad, win_rad], dim=2)
        else:
            rad = arch_rad if arch_rad is not None else win_rad
            assert rad is not None

        n_tot = n_b + n_win
        ir_m = self.ir_mask.to(device=dev).view(1, 1, 1, d_h)
        rad_ir = torch.where(ir_m, rad, torch.zeros_like(rad))
        k_ir = torch.where(ir_m, k_pre.float(), torch.zeros_like(k_pre, dtype=torch.float32))
        if center_bath == "unit_centered" and rad_ir.shape[2] > 1:
            mu = rad_ir.mean(dim=2, keepdim=True)
            rad_eff = F.normalize(rad_ir - mu, dim=-1, eps=1e-6)
            k_eff = F.normalize(k_ir - mu, dim=-1, eps=1e-6)
        elif center_bath == "schur_proj" and rad_ir.shape[2] > 1:
            mu_hat = F.normalize(rad_ir.mean(dim=2, keepdim=True), dim=-1, eps=1e-6)
            rad_eff = F.normalize(rad_ir - (rad_ir * mu_hat).sum(dim=-1, keepdim=True) * mu_hat, dim=-1, eps=1e-6)
            k_eff = F.normalize(k_ir - (k_ir * mu_hat).sum(dim=-1, keepdim=True) * mu_hat, dim=-1, eps=1e-6)
        else:
            rad_eff = F.normalize(rad_ir, dim=-1, eps=1e-6)
            k_eff = F.normalize(k_ir, dim=-1, eps=1e-6)

        if dev.type == "cuda":
            raw_sc = torch.matmul(k_eff.half(), rad_eff.half().transpose(-2, -1)).float()
        else:
            raw_sc = torch.matmul(k_eff, rad_eff.transpose(-2, -1))

        if m_sub > 1:
            sc_blk = raw_sc.reshape(B_b, n_kv, L_p, n_tot, m_sub).amax(dim=4)
        else:
            sc_blk = raw_sc.reshape(B_b, n_kv, L_p, n_tot)
        return sc_blk, n_b, n_win

    @torch.no_grad()
    def score_cold_blocks_tokens(
        self,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        cand_blocks: Sequence[int],
        *,
        scaling: float = 1.0,
        center_bath: str = "unit_centered",
        local_pair_blend: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage-1.5 ``O(1)`` exact single-token + coherent-pair Pre-RoPE IR refinement over a candidate pool.

        Unpacks ONLY the K-tensors (skipping V) of ``cand_blocks`` (e.g. ``<= 64`` blocks out of
        ``2,048-4,096``), centers them against the global archive bath mean (preserving exact
        multi-record symmetry and causal independence), and computes exact single-token and
        adjacent coherent-pair (``normalize(k_t + k_{t+1})`` via exact linearity, zero extra matmul)
        ``Q·K`` and ``K·K`` block-max resonance. Suppresses isolated single-token boilerplate
        collisions (e.g. digits/punctuation) while preserving single-entity sharpness.
        Strictly read-only. Returns ``(sc_q [B, n_q, L_p, M_c] fp32, sc_k [B, n_kv, L_p, M_c] fp32)``.
        """
        B_b, n_q, L_p, d_h = q_pre.shape
        n_kv = int(k_pre.shape[1])
        dev = q_pre.device
        m_c = len(cand_blocks)
        if self.is_dense_override or not self.is_global or m_c == 0:
            return (
                torch.empty((B_b, n_q, L_p, 0), device=dev, dtype=torch.float32),
                torch.empty((B_b, n_kv, L_p, 0), device=dev, dtype=torch.float32),
            )

        n_b = self.num_archived_blocks
        B_blk = int(self.config.block_size)
        S_cfg = int(self.config.sink_tokens)
        has_pre_arena = len(self.cold_blocks_pre) > 0
        arena = self.cold_blocks_pre if has_pre_arena else self.cold_blocks
        w_len = 0 if self.k_window_pre is None else int(self.k_window_pre.shape[2])

        k_cand = torch.zeros((B_b, n_kv, m_c, B_blk, d_h), device=dev, dtype=torch.float32)
        tok_valid = torch.zeros((m_c, B_blk), device=dev, dtype=torch.bool)

        arch_pos: list[int] = []
        arch_ids: list[int] = []
        for ci, bi_raw in enumerate(cand_blocks):
            bi = int(bi_raw)
            if 0 <= bi < n_b and len(arena) > bi:
                arch_pos.append(ci)
                arch_ids.append(bi)
            elif bi >= n_b and self.k_window_pre is not None and w_len > 0:
                wi = bi - n_b
                t0 = wi * B_blk
                t1 = min(w_len, t0 + B_blk)
                if t0 < t1:
                    kw = self.k_window_pre[:, :, t0:t1, :].detach().to(device=dev, dtype=torch.float32)
                    k_cand[:, :, ci, : (t1 - t0), :] = kw
                    tok_valid[ci, : (t1 - t0)] = True

        if arch_ids:
            uniq_ids, inv_idx = torch.unique(
                torch.tensor(arch_ids, dtype=torch.long, device=dev), return_inverse=True
            )
            k_u = arena.unpack_keys_unique(uniq_ids, device=dev, dtype=torch.float32)  # [B, n_kv, U_u, B_blk, d_h]
            if (not has_pre_arena) and self.inv_freq is not None:
                offs = torch.arange(B_blk, device=dev, dtype=torch.float32)
                pos_u = (S_cfg + uniq_ids.to(torch.float32).unsqueeze(1) * float(B_blk) + offs.unsqueeze(0)).reshape(-1)
                cs_u, sn_u = rope_cos_sin(self.inv_freq.to(device=dev), pos_u)
                rot_d = int(cs_u.shape[-1])
                U_u = int(uniq_ids.numel())
                k_u = invert_rope(
                    k_u,
                    cs_u.view(1, 1, U_u, B_blk, rot_d),
                    sn_u.view(1, 1, U_u, B_blk, rot_d),
                )
            pos_t = torch.tensor(arch_pos, dtype=torch.long, device=dev)
            k_cand[:, :, pos_t, :, :] = k_u.index_select(2, inv_idx)
            tok_valid[pos_t, :] = True

        ir_m = self.ir_mask.to(device=dev)
        ir_m5 = ir_m.view(1, 1, 1, 1, d_h)
        ir_m4 = ir_m.view(1, 1, 1, d_h)
        k_cand_ir = torch.where(ir_m5, k_cand, torch.zeros_like(k_cand))
        q_ir = torch.where(ir_m4, q_pre.float(), torch.zeros_like(q_pre, dtype=torch.float32))
        k_pr_ir = torch.where(ir_m4, k_pre.float(), torch.zeros_like(k_pre, dtype=torch.float32))

        # Global archive bath mean (strictly independent of candidate subset composition!)
        mu: torch.Tensor | None = None
        if center_bath != "none":
            if self._sub_bath_sum_pre is not None and len(self.radar_sub_pre) > 0:
                mu = self._sub_bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(self.radar_sub_pre))
            elif self._bath_sum_pre is not None and len(self.radar_centroids_pre) > 0:
                mu = self._bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(self.radar_centroids_pre))
            elif self.k_window_pre is not None and w_len > 0:
                mu = self.k_window_pre.detach().to(device=dev, dtype=torch.float32).mean(dim=2, keepdim=True)
            if mu is not None:
                mu = torch.where(ir_m4, mu, torch.zeros_like(mu))

        if center_bath == "unit_centered" and mu is not None:
            k_cand_q = F.normalize(k_cand_ir - mu.unsqueeze(3), dim=-1, eps=1e-6)
            k_cand_k = k_cand_q
            k_pr_eff = F.normalize(k_pr_ir - mu, dim=-1, eps=1e-6)
        elif center_bath == "schur_proj" and mu is not None:
            mu_hat = F.normalize(mu, dim=-1, eps=1e-6)
            mu_hat5 = mu_hat.unsqueeze(3)
            k_cand_q = k_cand_ir - (k_cand_ir * mu_hat5).sum(dim=-1, keepdim=True) * mu_hat5
            k_cand_k = F.normalize(k_cand_q, dim=-1, eps=1e-6)
            k_pr_eff = F.normalize(k_pr_ir - (k_pr_ir * mu_hat).sum(dim=-1, keepdim=True) * mu_hat, dim=-1, eps=1e-6)
        else:
            k_cand_q = k_cand_ir
            k_cand_k = F.normalize(k_cand_ir, dim=-1, eps=1e-6)
            k_pr_eff = F.normalize(k_pr_ir, dim=-1, eps=1e-6)

        k_flat_q = k_cand_q.reshape(B_b, n_kv, m_c * B_blk, d_h)
        k_flat_k = k_cand_k.reshape(B_b, n_kv, m_c * B_blk, d_h)
        n_groups = max(1, n_q // n_kv)
        q_g = q_ir.reshape(B_b, n_kv, n_groups * L_p, d_h)
        # Unconditional FP32 matmul on small O(1) candidate pool (<=96 blocks) prevents FP16 overflow on high-norm layers
        raw_q = torch.matmul(q_g, k_flat_q.transpose(-2, -1)) * float(scaling)
        raw_k = torch.matmul(k_pr_eff, k_flat_k.transpose(-2, -1))

        raw_q = raw_q.reshape(B_b, n_kv, n_groups, L_p, m_c, B_blk)
        raw_k = raw_k.reshape(B_b, n_kv, L_p, m_c, B_blk)
        w_pair = float(max(0.0, min(1.0, local_pair_blend)))
        all_valid = bool(tok_valid.all().item())
        if not all_valid:
            inv_m = ~tok_valid
            raw_q_m = raw_q.masked_fill(inv_m.view(1, 1, 1, 1, m_c, B_blk), float("-inf"))
            raw_k_m = raw_k.masked_fill(inv_m.view(1, 1, 1, m_c, B_blk), float("-inf"))
            has_any = tok_valid.any(dim=-1)
            sc_q1 = torch.where(has_any.view(1, 1, 1, 1, m_c), raw_q_m.amax(dim=-1), torch.zeros_like(raw_q[..., 0]))
            sc_k1 = torch.where(has_any.view(1, 1, 1, m_c), raw_k_m.amax(dim=-1), torch.zeros_like(raw_k[..., 0]))
        else:
            sc_q1 = raw_q.amax(dim=-1)
            sc_k1 = raw_k.amax(dim=-1)

        if w_pair > 0.0 and B_blk >= 2:
            # Exact bilinearity: pair BOTH probe side (u, u+1) and doc side (t, t+1) with ZERO extra matmuls!
            # <normalize(a_u + a_{u+1}), normalize(b_t + b_{t+1})> = (s_{u,t}+s_{u,t+1}+s_{u+1,t}+s_{u+1,t+1}) / (||a_pair||*||b_pair||)
            # True 2-token bigram matches score ~1.0 while isolated single-token collisions drop to ~0.5!
            cos_adj_k = (k_cand_k[..., :-1, :] * k_cand_k[..., 1:, :]).sum(dim=-1)  # [B, n_kv, m_c, B_blk-1]
            doc_norm_k = torch.sqrt((2.0 * (1.0 + cos_adj_k)).clamp_min(1e-6))

            # Doc-side paired scores (used directly when L_p < 2, or combined with probe-side pairing when L_p >= 2)
            doc_pair_k = raw_k[..., :-1] + raw_k[..., 1:]  # [B, n_kv, L_p, m_c, B_blk-1]
            doc_pair_q = raw_q[..., :-1] + raw_q[..., 1:]  # [B, n_kv, n_groups, L_p, m_c, B_blk-1]

            if L_p >= 2:
                # Probe-side adjacent pair norms for K·K (unit-normalized k_pr_eff)
                cos_pr_k = (k_pr_eff[..., :-1, :] * k_pr_eff[..., 1:, :]).sum(dim=-1)  # [B, n_kv, L_p-1]
                pr_norm_k = torch.sqrt((2.0 * (1.0 + cos_pr_k)).clamp_min(1e-6))
                bi_k = (doc_pair_k[:, :, :-1, :, :] + doc_pair_k[:, :, 1:, :, :]) / (
                    pr_norm_k.unsqueeze(-1).unsqueeze(-1) * doc_norm_k.unsqueeze(2)
                )  # [B, n_kv, L_p-1, m_c, B_blk-1]

                # Probe-side adjacent pair scaling for Q·K: preserve query norm magnitude (divide by sqrt(2) avg norm)
                q_4d = q_ir.reshape(B_b, n_kv, n_groups, L_p, d_h)
                qn_p = (q_4d[..., :-1, :] + q_4d[..., 1:, :]).norm(dim=-1)  # [B, n_kv, n_groups, L_p-1]
                qn_avg = 0.5 * (q_4d[..., :-1, :].norm(dim=-1) + q_4d[..., 1:, :].norm(dim=-1))
                q_scale_ratio = (qn_avg / qn_p.clamp_min(1e-6)).clamp(0.25, 2.0)  # preserves Q scale
                if center_bath == "unit_centered" and mu is not None:
                    bi_q = (doc_pair_q[:, :, :, :-1, :, :] + doc_pair_q[:, :, :, 1:, :, :]) * (
                        q_scale_ratio.unsqueeze(-1).unsqueeze(-1) / doc_norm_k.unsqueeze(2).unsqueeze(3)
                    )
                else:
                    bi_q = 0.25 * (doc_pair_q[:, :, :, :-1, :, :] + doc_pair_q[:, :, :, 1:, :, :])

                if not all_valid:
                    pair_valid = tok_valid[:, :-1] & tok_valid[:, 1:]
                    inv_pm = ~pair_valid
                    has_pair = pair_valid.any(dim=-1)
                    bi_q_m = bi_q.masked_fill(inv_pm.view(1, 1, 1, 1, m_c, B_blk - 1), float("-inf"))
                    bi_k_m = bi_k.masked_fill(inv_pm.view(1, 1, 1, m_c, B_blk - 1), float("-inf"))
                    bq_max = torch.where(has_pair.view(1, 1, 1, 1, m_c), bi_q_m.amax(dim=-1), sc_q1[:, :, :, :-1, :])
                    bk_max = torch.where(has_pair.view(1, 1, 1, m_c), bi_k_m.amax(dim=-1), sc_k1[:, :, :-1, :])
                else:
                    bq_max = bi_q.amax(dim=-1)
                    bk_max = bi_k.amax(dim=-1)

                # Project each bigram score [L_p-1] back onto its constituent probe tokens [L_p] via max
                sc_q2 = torch.full_like(sc_q1, float("-inf"))
                sc_q2[:, :, :, :-1, :] = torch.maximum(sc_q2[:, :, :, :-1, :], bq_max)
                sc_q2[:, :, :, 1:, :] = torch.maximum(sc_q2[:, :, :, 1:, :], bq_max)

                sc_k2 = torch.full_like(sc_k1, float("-inf"))
                sc_k2[:, :, :-1, :] = torch.maximum(sc_k2[:, :, :-1, :], bk_max)
                sc_k2[:, :, 1:, :] = torch.maximum(sc_k2[:, :, 1:, :], bk_max)
            else:
                pair_k = doc_pair_k / doc_norm_k.unsqueeze(2)
                if center_bath == "unit_centered" and mu is not None:
                    pair_q = doc_pair_q / doc_norm_k.unsqueeze(2).unsqueeze(3)
                else:
                    pair_q = 0.5 * doc_pair_q
                if not all_valid:
                    pair_valid = tok_valid[:, :-1] & tok_valid[:, 1:]
                    inv_pm = ~pair_valid
                    has_pair = pair_valid.any(dim=-1)
                    pair_q_m = pair_q.masked_fill(inv_pm.view(1, 1, 1, 1, m_c, B_blk - 1), float("-inf"))
                    pair_k_m = pair_k.masked_fill(inv_pm.view(1, 1, 1, m_c, B_blk - 1), float("-inf"))
                    sc_q2 = torch.where(has_pair.view(1, 1, 1, 1, m_c), pair_q_m.amax(dim=-1), sc_q1)
                    sc_k2 = torch.where(has_pair.view(1, 1, 1, m_c), pair_k_m.amax(dim=-1), sc_k1)
                else:
                    sc_q2 = pair_q.amax(dim=-1)
                    sc_k2 = pair_k.amax(dim=-1)

            sc_q = (1.0 - w_pair) * sc_q1 + w_pair * sc_q2
            sc_k = (1.0 - w_pair) * sc_k1 + w_pair * sc_k2
        else:
            sc_q = sc_q1
            sc_k = sc_k1
        return sc_q.reshape(B_b, n_q, L_p, m_c), sc_k

    @torch.no_grad()
    def unpack_blocks_pre_ir_map(
        self,
        block_indices: Sequence[int],
        *,
        device: torch.device | None = None,
    ) -> dict[int, torch.Tensor]:
        """Batch read-only K-only unpack of pre-RoPE IR keys ``{bi: [T_b, d_ir]}`` in ONE call."""
        if self.is_dense_override or not self.is_global or not block_indices:
            return {}
        n_b = self.num_archived_blocks
        B_blk = int(self.config.block_size)
        dev = device if device is not None else self.ir_mask.device
        ir_m = self.ir_mask.to(device=dev)
        has_pre_arena = len(self.cold_blocks_pre) > 0
        arena = self.cold_blocks_pre if has_pre_arena else self.cold_blocks
        w_len = 0 if self.k_window_pre is None else int(self.k_window_pre.shape[2])
        S_cfg = int(self.config.sink_tokens)

        out_map: dict[int, torch.Tensor] = {}
        arch_ids = sorted({int(bi) for bi in block_indices if 0 <= int(bi) < n_b and len(arena) > int(bi)})
        if arch_ids:
            idx_t = torch.tensor(arch_ids, dtype=torch.long, device=dev)
            k_u = arena.unpack_keys_unique(idx_t, device=dev, dtype=torch.float32)  # [B, n_kv, U_u, B_blk, d_h]
            if (not has_pre_arena) and self.inv_freq is not None:
                offs = torch.arange(B_blk, device=dev, dtype=torch.float32)
                pos_u = (S_cfg + idx_t.to(torch.float32).unsqueeze(1) * float(B_blk) + offs.unsqueeze(0)).reshape(-1)
                cs_u, sn_u = rope_cos_sin(self.inv_freq.to(device=dev), pos_u)
                rot_d = int(cs_u.shape[-1])
                U_u = int(idx_t.numel())
                k_u = invert_rope(
                    k_u,
                    cs_u.view(1, 1, U_u, B_blk, rot_d),
                    sn_u.view(1, 1, U_u, B_blk, rot_d),
                )
            k_ir_all = k_u[0, :, :, :, ir_m].permute(1, 2, 0, 3).reshape(len(arch_ids), B_blk, -1)
            for ui, bi_i in enumerate(arch_ids):
                out_map[bi_i] = k_ir_all[ui]

        win_ids = sorted({int(bi) for bi in block_indices if int(bi) >= n_b})
        if win_ids and self.k_window_pre is not None and w_len > 0:
            for bi_i in win_ids:
                wi = bi_i - n_b
                t0 = wi * B_blk
                t1 = min(w_len, t0 + B_blk)
                if t0 < t1:
                    kw = self.k_window_pre[0, :, t0:t1, :].detach().to(device=dev, dtype=torch.float32)
                    out_map[bi_i] = kw[:, :, ir_m].transpose(0, 1).reshape(t1 - t0, -1)
        return out_map

    @torch.no_grad()
    def unpack_span_pre_ir(
        self,
        block_indices: Sequence[int],
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor | None:
        """Read-only K-only unpack of pre-RoPE IR keys ``[T_span, d_ir]`` for a small list of block IDs.

        Supports both archived cold blocks (`0 .. n_b - 1`) and trailing window blocks (`>= n_b`),
        used by Phase B3 causal coherence-boundary snapping without mutating cache state.
        """
        blk_map = self.unpack_blocks_pre_ir_map(block_indices, device=device)
        parts = [blk_map[int(bi)] for bi in block_indices if int(bi) in blk_map]
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    def unfold_blocks(
        self,
        top_blk: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        content_frame: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather & dequantize ONLY the selected cold blocks into ``[B, n_kv, L_q, k_eff * B_blk, d_h]``."""
        B_batch, n_kv, L_q, k_eff = top_blk.shape
        B_blk = self.config.block_size
        if k_eff == 0:
            empty = torch.empty((B_batch, n_kv, L_q, 0, self.head_dim), device=device, dtype=dtype)
            return empty, empty

        arena = self.active_cold_arena(content_frame=content_frame)
        uniq_t = torch.unique(top_blk)
        k_stack, v_stack = arena.unpack_unique(uniq_t, device=device, dtype=dtype)
        self.last_unique_unfolded_tokens = float(k_eff * B_blk)

        lut = torch.empty(len(arena), dtype=torch.long, device=device)
        lut[uniq_t] = torch.arange(int(uniq_t.numel()), dtype=torch.long, device=device)
        remapped = lut[top_blk]

        b_idx = torch.arange(B_batch, device=device).view(B_batch, 1, 1, 1)
        h_idx = torch.arange(n_kv, device=device).view(1, n_kv, 1, 1)
        k_unf = k_stack[b_idx, h_idx, remapped].reshape(B_batch, n_kv, L_q, k_eff * B_blk, self.head_dim)
        v_unf = v_stack[b_idx, h_idx, remapped].reshape(B_batch, n_kv, L_q, k_eff * B_blk, self.head_dim)
        return k_unf, v_unf

    def unfold_blocks_with_halo(
        self,
        top_blk: torch.Tensor,
        *,
        halo: int,
        device: torch.device,
        dtype: torch.dtype,
        content_frame: bool = False,
        blk_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather selected cold blocks expanded by ``+-halo`` boundary tokens, deduplicated in ascending order."""
        B_batch, n_kv, L_q, k_eff = top_blk.shape
        if k_eff == 0 or halo <= 0 or self.num_archived_blocks == 0:
            k_unf, v_unf = self.unfold_blocks(top_blk, device=device, dtype=dtype, content_frame=content_frame)
            if blk_valid is None:
                keep = torch.ones((B_batch, n_kv, L_q, int(k_unf.shape[3])), dtype=torch.bool, device=device)
            else:
                B_blk = self.config.block_size
                keep = blk_valid.to(device=device).unsqueeze(-1).expand(B_batch, n_kv, L_q, k_eff, B_blk).reshape(
                    B_batch, n_kv, L_q, k_eff * B_blk
                )
            return k_unf, v_unf, keep

        blk_ids, in_blk, keep = self.build_token_gather_indices(top_blk, halo=halo, blk_valid=blk_valid)
        arena = self.active_cold_arena(content_frame=content_frame)
        uniq_t = torch.unique(blk_ids)
        k_stack, v_stack = arena.unpack_unique(uniq_t, device=device, dtype=dtype)

        lut = torch.empty(len(arena), dtype=torch.long, device=device)
        lut[uniq_t] = torch.arange(int(uniq_t.numel()), dtype=torch.long, device=device)
        remapped_blk = lut[blk_ids]

        b_idx = torch.arange(B_batch, device=device).view(B_batch, 1, 1, 1)
        h_idx = torch.arange(n_kv, device=device).view(1, n_kv, 1, 1)
        k_unf = k_stack[b_idx, h_idx, remapped_blk, in_blk]
        v_unf = v_stack[b_idx, h_idx, remapped_blk, in_blk]
        return k_unf, v_unf, keep

    def get_hot_sw_kv(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact hot ``[sinks | sliding_window]`` tensors ``[B, n_kv, L_sw, d_h]``."""
        parts_k, parts_v = [], []
        if self.k_sink is not None and self.v_sink is not None:
            parts_k.append(self.k_sink)
            parts_v.append(self.v_sink)
        if self.k_window is not None and self.v_window is not None:
            parts_k.append(self.k_window)
            parts_v.append(self.v_window)
        if not parts_k:
            raise RuntimeError(f"FoldKVLayer {self.layer_idx} is empty.")
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)

    def get_hot_sw_pre_kv(self) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return content-frame hot ``(k_window_pre, v_sw, S_len, W_len)`` for re-basing."""
        S_len = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        W_len = 0 if self.k_window_pre is None else int(self.k_window_pre.shape[2])
        parts_v = []
        if self.v_sink is not None:
            parts_v.append(self.v_sink)
        if self.v_window is not None:
            parts_v.append(self.v_window)
        v_sw = torch.cat(parts_v, dim=2)
        k_wp = self.k_window_pre if self.k_window_pre is not None else torch.empty_like(self.k_sink[:, :, :0, :])  # type: ignore[index]
        return k_wp, v_sw, S_len, W_len

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard HuggingFace ``CacheLayerMixin.update`` entrypoint (works without hooks)."""
        ck: dict[str, Any] = {}
        if isinstance(cache_kwargs, dict):
            ck.update(cache_kwargs)
        nested = kwargs.get("kwargs")
        if isinstance(nested, dict):
            ck.update(nested)
        ck.update({k: v for k, v in kwargs.items() if k != "kwargs"})
        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        if self.k_sink is not None and self.v_sink is not None:
            parts_k.append(self.k_sink)
            parts_v.append(self.v_sink)
        if self.k_window is not None and self.v_window is not None:
            parts_k.append(self.k_window)
            parts_v.append(self.v_window)
        parts_k.append(key_states)
        parts_v.append(value_states)
        k_out = torch.cat(parts_k, dim=2)
        v_out = torch.cat(parts_v, dim=2)

        self.append_tokens(
            key_states,
            value_states,
            cos=ck.get("cos"),
            sin=ck.get("sin"),
            positions=ck.get("cache_position"),
        )
        self.keys = k_out
        self.values = v_out
        return k_out, v_out

    def _validate_crop_length(self, maximum_length: int) -> int:
        """Resolve and validate ``maximum_length`` without mutating state (fail-closed on archived rollback)."""
        if maximum_length == 0:
            return 0
        resolved = (self.total_tokens + maximum_length) if maximum_length < 0 else int(maximum_length)
        if resolved < 0:
            raise ValueError(
                f"Cannot crop FoldKVLayer {self.layer_idx} by {maximum_length}: resolved length {resolved} < 0 "
                "(use crop(0) to clear the entire cache)."
            )
        if (not self.is_dense_override) and self.archived_tokens > 0:
            s_len = 0 if self.k_sink is None else int(self.k_sink.shape[2])
            min_valid = s_len + self.archived_tokens
            if resolved < min_valid:
                raise ValueError(
                    f"Cannot crop FoldKVLayer {self.layer_idx} to {resolved} tokens: tokens [0..{min_valid}) "
                    f"span sinks ({s_len}) + compressed cold archive ({self.archived_tokens}); "
                    "use crop(0) to reset the entire cache cleanly."
                )
        return resolved

    def crop(self, maximum_length: int) -> None:
        """Roll back the active window to ``maximum_length`` tokens.

        Rollback semantics: strictly truncating ``total_tokens`` invalidates any active
        ``decode_lock_chart`` state (since locked pages belonged to discarded decode steps);
        a no-op crop (``resolved >= total_tokens``) leaves the active lock untouched.
        """
        resolved = self._validate_crop_length(maximum_length)
        if resolved == 0:
            self.reset()
            return
        if resolved >= self.total_tokens:
            return
        if self.is_dense_override:
            if self._dense_k_buf is not None and self._dense_v_buf is not None:
                self.k_window = self._dense_k_buf[:, :, :resolved, :]
                self.v_window = self._dense_v_buf[:, :, :resolved, :]
            elif self.k_window is not None:
                self.k_window = self.k_window[:, :, :resolved, :].contiguous().clone()
                self.v_window = self.v_window[:, :, :resolved, :].contiguous().clone()  # type: ignore[index]
            self.total_tokens = resolved
            self.clear_decode_lock()
            return
        s_len = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        if self.archived_tokens == 0 and resolved <= s_len:
            if self.k_sink is not None:
                self.k_sink = self.k_sink[:, :, :resolved, :].contiguous().clone()
                self.v_sink = self.v_sink[:, :, :resolved, :].contiguous().clone()  # type: ignore[index]
                self.k_sink_pre = self.k_sink_pre[:, :, :resolved, :].contiguous().clone()  # type: ignore[index]
            self.k_window = self.v_window = self.k_window_pre = self.window_positions = None
        else:
            w_keep = resolved - (s_len + self.archived_tokens)
            if self.k_window is not None:
                if w_keep == 0:
                    self.k_window = self.v_window = self.k_window_pre = self.window_positions = None
                else:
                    self.k_window = self.k_window[:, :, :w_keep, :].contiguous().clone()
                    self.v_window = self.v_window[:, :, :w_keep, :].contiguous().clone()  # type: ignore[index]
                    self.k_window_pre = self.k_window_pre[:, :, :w_keep, :].contiguous().clone()  # type: ignore[index]
                    self.window_positions = self.window_positions[:w_keep].contiguous().clone()  # type: ignore[index]
        self.total_tokens = resolved
        self.clear_decode_lock()

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats == 1:
            return
        if self.is_dense_override and self._dense_k_buf is not None and self._dense_v_buf is not None:
            cur = 0 if self.k_window is None else int(self.k_window.shape[2])
            self._dense_k_buf = self._dense_k_buf.repeat_interleave(repeats, dim=0).contiguous()
            self._dense_v_buf = self._dense_v_buf.repeat_interleave(repeats, dim=0).contiguous()
            self.k_window = self._dense_k_buf[:, :, :cur, :]
            self.v_window = self._dense_v_buf[:, :, :cur, :]
        else:
            for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
                t = getattr(self, attr)
                if t is not None:
                    setattr(self, attr, t.repeat_interleave(repeats, dim=0).contiguous())
        self.cold_blocks.batch_repeat_interleave(repeats)
        self.cold_blocks_pre.batch_repeat_interleave(repeats)
        for slab in (
            self.radar_centroids_pre,
            self.radar_centroids_lab,
            self.radar_box_min,
            self.radar_box_max,
            self.radar_box_min_pre,
            self.radar_box_max_pre,
            self.radar_sub_pre,
            self.radar_sub_lab,
        ):
            slab.batch_repeat_interleave(repeats)
        for bs_attr in ("_bath_sum_pre", "_bath_sum_lab", "_sub_bath_sum_pre", "_sub_bath_sum_lab"):
            bs = getattr(self, bs_attr)
            if bs is not None:
                setattr(self, bs_attr, bs.repeat_interleave(repeats, dim=0).contiguous())
        self._ivf_index = None
        self._ivf_built_blocks = 0
        self._ivf_anchor_blocks = 0
        if self._locked_top_blk is not None:
            self._locked_top_blk = self._locked_top_blk.repeat_interleave(repeats, dim=0).contiguous()
        if self._locked_blk_valid is not None:
            self._locked_blk_valid = self._locked_blk_valid.repeat_interleave(repeats, dim=0).contiguous()
        self.keys = None
        self.values = None

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.is_dense_override and self._dense_k_buf is not None and self._dense_v_buf is not None:
            cur = 0 if self.k_window is None else int(self.k_window.shape[2])
            idx = indices.to(device=self._dense_k_buf.device, dtype=torch.long)
            self._dense_k_buf = self._dense_k_buf.index_select(0, idx).contiguous()
            self._dense_v_buf = self._dense_v_buf.index_select(0, idx).contiguous()
            self.k_window = self._dense_k_buf[:, :, :cur, :]
            self.v_window = self._dense_v_buf[:, :, :cur, :]
        else:
            for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
                t = getattr(self, attr)
                if t is not None:
                    setattr(self, attr, t.index_select(0, indices.to(device=t.device, dtype=torch.long)).contiguous())
        self.cold_blocks.batch_select_indices(indices)
        self.cold_blocks_pre.batch_select_indices(indices)
        for slab in (
            self.radar_centroids_pre,
            self.radar_centroids_lab,
            self.radar_box_min,
            self.radar_box_max,
            self.radar_box_min_pre,
            self.radar_box_max_pre,
            self.radar_sub_pre,
            self.radar_sub_lab,
        ):
            slab.batch_select_indices(indices)
        for bs_attr in ("_bath_sum_pre", "_bath_sum_lab", "_sub_bath_sum_pre", "_sub_bath_sum_lab"):
            bs = getattr(self, bs_attr)
            if bs is not None:
                setattr(
                    self,
                    bs_attr,
                    bs.index_select(0, indices.to(device=bs.device, dtype=torch.long)).contiguous(),
                )
        self._ivf_index = None
        self._ivf_built_blocks = 0
        self._ivf_anchor_blocks = 0
        if self._locked_top_blk is not None:
            self._locked_top_blk = self._locked_top_blk.index_select(
                0, indices.to(device=self._locked_top_blk.device, dtype=torch.long)
            ).contiguous()
        if self._locked_blk_valid is not None:
            self._locked_blk_valid = self._locked_blk_valid.index_select(
                0, indices.to(device=self._locked_blk_valid.device, dtype=torch.long)
            ).contiguous()
        self.keys = None
        self.values = None

    def extract_ir_centroids(self, *, content_frame: bool = True) -> torch.Tensor | None:
        """Export stacked IR centroids ``[B, n_kv, N_b, d_h]`` for Gate 18 PortableVault."""
        src = self.radar_centroids_pre if content_frame else self.radar_centroids_lab
        if not src:
            return None
        return src.as_tensor(torch.device("cpu"), dtype=torch.float32).detach().clone()

    def memory_bytes(self) -> dict[str, int]:
        """Honest per-layer byte accounting separating theoretical packed vs. actual resident storage."""
        hot_kv = 0
        for t in (self.k_sink, self.v_sink, self.k_window, self.v_window):
            if t is not None:
                hot_kv += int(t.numel() * t.element_size())
        if self.is_dense_override and self._dense_k_buf is not None and self._dense_v_buf is not None:
            hot_kv_allocated = int(
                self._dense_k_buf.numel() * self._dense_k_buf.element_size()
                + self._dense_v_buf.numel() * self._dense_v_buf.element_size()
            )
        else:
            hot_kv_allocated = hot_kv
        hot_pre_resident = 0
        for t in (self.k_sink_pre, self.k_window_pre, self.window_positions):
            if t is not None:
                hot_pre_resident += int(t.numel() * t.element_size())

        n_b = self.num_archived_blocks
        ref_t = self.k_sink if self.k_sink is not None else self.k_window
        n_kv = int(ref_t.shape[1]) if ref_t is not None else 0
        b_sz = int(ref_t.shape[0]) if ref_t is not None else 1
        n_ir = int(self.ir_mask.sum().item())
        if self.is_dense_override or n_b == 0:
            radar_bytes = 0
        elif self.use_ir_envelope:
            radar_bytes = b_sz * n_kv * n_b * (2 * (math.ceil(n_ir * self.envelope_bits / 8.0) + 4))
        else:
            per_blk = (n_ir + 1) // 2 + 4
            if self.radar_mode == "content_ir_box":
                per_blk *= 2
            elif self.config.radar_subblocks > 1:
                per_blk *= int(self.config.radar_subblocks)
            radar_bytes = b_sz * n_kv * n_b * per_blk

        radar_slabs = (
            self.radar_centroids_pre,
            self.radar_centroids_lab,
            self.radar_box_min,
            self.radar_box_max,
            self.radar_box_min_pre,
            self.radar_box_max_pre,
            self.radar_sub_pre,
            self.radar_sub_lab,
        )
        radar_occupied = sum(slab.occupied_bytes() for slab in radar_slabs)
        radar_resident = sum(slab.allocated_bytes() for slab in radar_slabs)
        for bs in (self._bath_sum_pre, self._bath_sum_lab, self._sub_bath_sum_pre, self._sub_bath_sum_lab):
            if bs is not None:
                radar_resident += int(bs.numel() * bs.element_size())

        cold_packed = self.cold_blocks.theoretical_packed_bytes() + self.cold_blocks_pre.theoretical_packed_bytes()
        cold_occupied = self.cold_blocks.occupied_tensor_bytes() + self.cold_blocks_pre.occupied_tensor_bytes()
        cold_resident = self.cold_blocks.allocated_tensor_bytes() + self.cold_blocks_pre.allocated_tensor_bytes()
        ivf_resident = sum(idx.resident_bytes() for idx in self._ivf_index) if self._ivf_index is not None else 0
        native_bf16 = b_sz * n_kv * self.total_tokens * self.head_dim * 2 * 2

        return {
            "hot_kv_bytes": hot_kv,
            "hot_kv_allocated_bytes": hot_kv_allocated,
            "hot_pre_resident_bytes": hot_pre_resident,
            "radar_bytes": radar_bytes,
            "radar_occupied_bytes": radar_occupied,
            "radar_resident_bytes": radar_resident,
            "ivf_resident_bytes": ivf_resident,
            "cold_packed_bytes": cold_packed,
            "cold_occupied_bytes": cold_occupied,
            "cold_resident_bytes": cold_resident,
            "native_bf16_bytes": native_bf16,
        }


class FoldKVCache(Cache):
    """Drop-in HuggingFace ``Cache`` implementing M7+M8 Reversible Virtual Memory."""

    def __init__(
        self,
        *,
        num_layers: int,
        head_dim: int,
        config: FoldKVConfig | None = None,
        inv_freq: torch.Tensor | None = None,
        has_qk_norm: bool = False,
        is_mla: bool = False,
        global_layer_indices: tuple[int, ...] | None = None,
        model_spec: ModelGeometrySpec | None = None,
    ) -> None:
        self.fold_config = config if config is not None else FoldKVConfig()
        self.model_spec = model_spec
        self.inv_freq = inv_freq.detach().float().clone() if inv_freq is not None else None
        self.head_dim = int(head_dim)
        self.ir_mask = compute_rope_ir_mask(self.inv_freq, self.head_dim, block_size=self.fold_config.block_size)

        if self.fold_config.radar_mode == "auto":
            if is_mla or has_qk_norm or head_dim >= 256:
                resolved_radar = "ir_centroid_clean"
            else:
                resolved_radar = "content_ir_box"
        else:
            resolved_radar = self.fold_config.radar_mode
        self.resolved_radar_mode = resolved_radar

        glob_set = set(global_layer_indices) if global_layer_indices is not None else set(range(num_layers))
        dense_set = set(range(max(0, int(self.fold_config.dense_first_layers)))) | set(self.fold_config.dense_layers)
        env_cut = (
            int(math.ceil(num_layers * max(0.0, min(1.0, float(self.fold_config.envelope_layer_frac))) - 1e-9))
            if resolved_radar == "depth_adaptive_ir"
            else 0
        )
        rebased_dense_fp16 = (
            self.fold_config.dense_rope_mode == "rebased_fp16" and bool(self.fold_config.rebase_positions)
        )
        folded_indices = [li for li in range(num_layers) if (li in glob_set) and not ((li in dense_set) and not rebased_dense_fp16)]
        boundary_cold_set = (
            set(folded_indices[:2]) | set(folded_indices[-2:])
            if (self.fold_config.cold_bits_boundary is not None and folded_indices)
            else set()
        )
        layers = [
            FoldKVLayer(
                layer_idx=li,
                config=self.fold_config,
                head_dim=self.head_dim,
                inv_freq=self.inv_freq,
                ir_mask=self.ir_mask,
                radar_mode=resolved_radar,
                is_global=(li in glob_set),
                is_dense_override=((li in dense_set) and (not rebased_dense_fp16)),
                use_ir_envelope=(resolved_radar == "depth_adaptive_ir" and li < env_cut),
                envelope_bits=self.fold_config.envelope_bits,
                cold_bits_override=(
                    None
                    if ((li in dense_set) and rebased_dense_fp16)
                    else (
                        self.fold_config.cold_bits_boundary
                        if (li in boundary_cold_set and self.fold_config.cold_bits_boundary is not None)
                        else self.fold_config.cold_bits
                    )
                ),
                base_k_unfold_override=(
                    max(self.fold_config.k_unfold, self.fold_config.dense_rebased_k)
                    if ((li in dense_set) and rebased_dense_fp16)
                    else self.fold_config.k_unfold
                ),
            )
            for li in range(num_layers)
        ]
        self.band_discovery_report: Any = None
        self._bulk_prefill_active: bool = False
        self._bypass_active: bool = False
        self._read_only_probe_active: bool = False
        super().__init__(layers=layers)

    @contextmanager
    def bypass(self) -> Iterator["FoldKVCache"]:
        """Temporarily bypass attached FoldKV attention hooks without mutating cache state.

        Allows standalone read-only probes, silent mirror-symmetric deliberation, and compact
        clean-desk generation to run on the same attached model while leaving the archived
        long-context ``FoldKVCache`` bit-exact and untouched.
        """
        prev = self._bypass_active
        self._bypass_active = True
        try:
            yield self
        finally:
            self._bypass_active = prev

    @contextmanager
    def read_only_probe(self) -> Iterator["FoldKVCache"]:
        """Allow forward passes to attend read-only against this ``FoldKVCache`` with ZERO state mutation.

        Query/probe tokens attend causally to sinks, unfolded cold blocks, sliding window, and themselves,
        while skipping ``append_tokens``, block eviction, dense slab expansion, and decode-lock updates.
        """
        prev = self._read_only_probe_active
        self._read_only_probe_active = True
        try:
            yield self
        finally:
            self._read_only_probe_active = prev

    @contextmanager
    def bulk_prefill(self) -> Iterator["FoldKVCache"]:
        """Enable fast bulk-history ingestion mode across attached attention hooks.

        Inside this context, ``prefill_k_unfold`` (e.g. ``0`` for window-only bulk
        ingestion) and ``adaptive_k_prefill=False`` apply uniformly to every chunk
        (preserving exact chunk-size invariance across bulk history). Exit this
        context before running the question prompt or decode tokens so query tokens
        always unfold full cold memory with full adaptive-k budget.
        """
        prev = self._bulk_prefill_active
        self._bulk_prefill_active = True
        try:
            yield self
        finally:
            self._bulk_prefill_active = prev

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        config: FoldKVConfig | None = None,
        *,
        auto_dense_layers: int = 0,
        tokenizer: Any = None,
        band_report: Any = None,
        dense_band_strategy: str = "anchor0_top_q2",
        **kwargs: Any,
    ) -> "FoldKVCache":
        """Construct a properly configured ``FoldKVCache`` automatically from any HF CausalLM.

        Optionally set ``auto_dense_layers > 0`` (with ``tokenizer=...`` or a precomputed
        ``band_report=...``) to select ``dense_layers`` automatically via task-disjoint
        ``discover_living_bands(model, tokenizer)``.
        """
        if config is None:
            cfg = FoldKVConfig(**kwargs)
        elif kwargs:
            merged = config.to_dict()
            merged.update(kwargs)
            cfg = FoldKVConfig(**merged)
        else:
            cfg = config

        resolved_report = band_report
        if int(auto_dense_layers) > 0:
            if resolved_report is None:
                if tokenizer is None:
                    raise ValueError(
                        "auto_dense_layers > 0 requires either tokenizer=... or a precomputed band_report=..."
                    )
                from coherence_llm.living.anatomy_bands import discover_living_bands

                resolved_report = discover_living_bands(model, tokenizer)
            auto_sel = select_dense_layers_from_bands(
                resolved_report,
                max_dense_layers=int(auto_dense_layers),
                strategy=dense_band_strategy,
            )
            merged_cfg = cfg.to_dict()
            merged_cfg["dense_layers"] = tuple(sorted(set(cfg.dense_layers) | set(auto_sel)))
            cfg = FoldKVConfig(**merged_cfg)

        spec = inspect_model(model, block_size=cfg.block_size)
        if cfg.dense_rope_mode == "slow_clamp" and cfg.dense_native_max_pos == 0:
            native_mp = int(getattr(getattr(model, "config", None), "max_position_embeddings", 0) or 0)
            if native_mp > 0:
                merged_mp = cfg.to_dict()
                merged_mp["dense_native_max_pos"] = native_mp
                cfg = FoldKVConfig(**merged_mp)
        inv_freq = extract_inv_freq(model)
        cache = cls(
            num_layers=spec.num_layers,
            head_dim=spec.head_dim,
            config=cfg,
            inv_freq=inv_freq,
            has_qk_norm=spec.has_qk_norm,
            is_mla=spec.is_mla,
            global_layer_indices=spec.global_layer_indices,
            model_spec=spec,
        )
        cache.band_discovery_report = resolved_report
        return cache

    def get_layer(self, layer_idx: int) -> FoldKVLayer:
        return self.layers[layer_idx]  # type: ignore[return-value]

    def crop(self, max_length: int) -> None:
        """Atomically crop all layers (preflights archived boundaries before mutating any layer)."""
        if max_length == 0:
            for layer in self.layers:
                assert isinstance(layer, FoldKVLayer)
                layer.reset()
            return
        for layer in self.layers:
            assert isinstance(layer, FoldKVLayer)
            layer._validate_crop_length(max_length)
        for layer in self.layers:
            assert isinstance(layer, FoldKVLayer)
            layer.crop(max_length)

    def memory_stats(self) -> dict[str, Any]:
        """Aggregate honest whole-cache byte accounting across all layers.

        Separates logical bit-packed payload (``cold_packed_mib`` / ``cold_occupied_mib``)
        from true allocated backing-slab tensor storage (``cold_resident_mib`` /
        ``radar_resident_mib`` / ``total_resident_mib``).
        """
        agg = {
            "hot_kv_bytes": 0,
            "hot_kv_allocated_bytes": 0,
            "hot_pre_resident_bytes": 0,
            "radar_bytes": 0,
            "radar_occupied_bytes": 0,
            "radar_resident_bytes": 0,
            "ivf_resident_bytes": 0,
            "cold_packed_bytes": 0,
            "cold_occupied_bytes": 0,
            "cold_resident_bytes": 0,
            "native_bf16_bytes": 0,
        }
        archived_blocks = 0
        dense_layer_ids: list[int] = []
        adapt_k_vals: list[float] = []
        adapt_k_max = 0
        radar_pr_vals: list[float] = []
        for layer in self.layers:
            assert isinstance(layer, FoldKVLayer)
            m = layer.memory_bytes()
            for k in agg:
                agg[k] += m[k]
            archived_blocks = max(archived_blocks, layer.num_archived_blocks)
            if layer.is_dense_override:
                dense_layer_ids.append(layer.layer_idx)
            elif layer.last_adaptive_k_mean > 0.0:
                adapt_k_vals.append(layer.last_adaptive_k_mean)
                adapt_k_max = max(adapt_k_max, layer.last_adaptive_k_max)
                if layer.last_radar_pr_mean > 0.0:
                    radar_pr_vals.append(layer.last_radar_pr_mean)

        hot_total = agg["hot_kv_bytes"] + agg["radar_bytes"]
        whole_packed = hot_total + agg["cold_packed_bytes"]
        total_resident = (
            agg["hot_kv_allocated_bytes"]
            + agg["hot_pre_resident_bytes"]
            + agg["radar_resident_bytes"]
            + agg["ivf_resident_bytes"]
            + agg["cold_resident_bytes"]
        )
        native = max(agg["native_bf16_bytes"], 1)
        return {
            "seq_len": self.get_seq_length(),
            "archived_blocks_per_layer": archived_blocks,
            "resolved_radar_mode": self.resolved_radar_mode,
            "index_mode": self.fold_config.index_mode,
            "rebase_positions": self.fold_config.rebase_positions,
            "dense_first_layers": self.fold_config.dense_first_layers,
            "dense_layers": dense_layer_ids,
            "adaptive_k_max": self.fold_config.adaptive_k_max,
            "last_adaptive_k_mean": (sum(adapt_k_vals) / len(adapt_k_vals)) if adapt_k_vals else 0.0,
            "last_adaptive_k_max": adapt_k_max,
            "last_radar_pr_mean": (sum(radar_pr_vals) / len(radar_pr_vals)) if radar_pr_vals else 0.0,
            "native_bf16_mib": agg["native_bf16_bytes"] / (1024.0**2),
            "hot_kv_allocated_bytes": agg["hot_kv_allocated_bytes"],
            "hot_kv_allocated_mib": agg["hot_kv_allocated_bytes"] / (1024.0**2),
            "hot_total_mib": hot_total / (1024.0**2),
            "hot_pre_resident_mib": agg["hot_pre_resident_bytes"] / (1024.0**2),
            "radar_index_mib": agg["radar_bytes"] / (1024.0**2),
            "radar_occupied_mib": agg["radar_occupied_bytes"] / (1024.0**2),
            "radar_resident_mib": agg["radar_resident_bytes"] / (1024.0**2),
            "ivf_resident_mib": agg["ivf_resident_bytes"] / (1024.0**2),
            "cold_packed_mib": agg["cold_packed_bytes"] / (1024.0**2),
            "cold_occupied_mib": agg["cold_occupied_bytes"] / (1024.0**2),
            "cold_resident_mib": agg["cold_resident_bytes"] / (1024.0**2),
            "total_resident_mib": total_resident / (1024.0**2),
            "hot_compression_ratio": float(native) / max(float(hot_total), 1.0),
            "whole_cache_compression_ratio": float(native) / max(float(whole_packed), 1.0),
        }
