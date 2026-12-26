"""FoldKVCache: Reversible Virtual-Memory KV Cache for HuggingFace Transformers.

Implements the audited M7+M8 stack (Gates 11A-v2, 15, 16A, 16B, 17A, 17D) backed by
Lean 4 Modules 20, 22, 23 (RingBufferRoPEKVShareLaws, FoldCoreVirtualMemoryLaws,
FoldCoreGaugeCapitalBridge):
  1. Exact hot sinks [0..S) + exact sliding window of width W.
  2. Automatic block-aligned archiving of exited history into a 3-bit KIVI cold shadow
     (host-offloadable) paired with 4-bit clean post-quantization pre-RoPE IR-Key
     centroids (with UV dims hard-zeroed post-quantization).
  3. Optional sub-linear Semantic IVF Level-1 cluster index (Gate 16A Part 3).
  4. Optional Window-Anchored Content-Frame Position Re-Basing (Gate 17D / Lean M22),
     keeping every rotary position strictly bounded independent of sequence length T.
  5. Honest whole-cache byte accounting (sinks + window + unfolded + radar + cold archive).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

from coherence_llm.memory.ivf import SphericalIVFIndex
from coherence_llm.memory.quant import (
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


@dataclass
class FoldKVConfig:
    """Configuration for ``FoldKVCache`` reversible virtual memory."""

    block_size: int = 32
    sink_tokens: int = 4
    window_size: int = 256
    k_unfold: int = 8
    cold_bits: int | None = 3           # 3 = audited KIVI-3 cold shadow; None/16 = exact lossless
    kivi_group_size: int = 64
    radar_mode: str = "auto"            # "auto" | "ir_centroid_clean" | "content_ir_box" | "depth_adaptive_ir" | "exact_oracle"
    envelope_layer_frac: float = 1.0 / 3.0  # Early lexical fraction (ceil(L/3)) using Clean Pre-RoPE IR Envelope in depth_adaptive_ir mode
    envelope_bits: int = 4              # Clean floor/ceil quantization bits for Pre-RoPE IR Envelope (4 or 8)
    seam_halo: int = 0                  # Optional +-token boundary overlap halo unfolded around selected blocks (0 extra index bytes)
    index_mode: str = "flat"            # "flat" | "ivf"
    ivf_clusters: int = 32
    ivf_nprobe: int = 6
    rebase_positions: bool = False      # Gate 17D 64K window-anchored content-frame position re-basing
    offload_cold_to_cpu: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        use_ir_envelope: bool = False,
        envelope_bits: int = 4,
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
        self.use_ir_envelope = bool(use_ir_envelope)
        self.envelope_bits = int(envelope_bits)

        self.reset()

    def reset(self) -> None:
        self.total_tokens: int = 0
        self.archived_tokens: int = 0
        self.k_sink: torch.Tensor | None = None          # [B, n_kv, <=S, d_h] (lab-frame)
        self.v_sink: torch.Tensor | None = None
        self.k_sink_pre: torch.Tensor | None = None      # content-frame sinks (for re-basing)
        self.k_window: torch.Tensor | None = None        # [B, n_kv, <=W+B-1, d_h] (lab-frame)
        self.v_window: torch.Tensor | None = None
        self.k_window_pre: torch.Tensor | None = None    # content-frame window
        self.window_positions: torch.Tensor | None = None  # [L_w] float32

        # Archived cold blocks (each stores B tokens, compressed in 3-bit KIVI)
        self.cold_blocks: list[PackedKIVIBlock] = []
        # Pre-RoPE (content-frame) cold keys when rebase_positions=True
        self.cold_blocks_pre: list[PackedKIVIBlock] = []
        # 4-bit clean IR centroids per block
        self.radar_centroids_pre: list[torch.Tensor] = []  # each [B, n_kv, 1, d_h] float32
        self.radar_centroids_lab: list[torch.Tensor] = []  # each [B, n_kv, 1, d_h] float32
        self.radar_box_min: list[torch.Tensor] = []        # each [B, n_kv, 1, d_h] float32 (lab mean_pos or content frame)
        self.radar_box_max: list[torch.Tensor] = []        # each [B, n_kv, 1, d_h] float32
        self.radar_box_min_pre: list[torch.Tensor] = []    # each [B, n_kv, 1, d_h] float32 (pure content frame for re-basing)
        self.radar_box_max_pre: list[torch.Tensor] = []    # each [B, n_kv, 1, d_h] float32
        self.block_mean_pos: list[float] = []

        # Cached IVF index & incremental radar concatenation buffers (invalidated on reset)
        self._ivf_index: SphericalIVFIndex | None = None
        self._ivf_built_blocks: int = 0
        self.last_ivf_scanned_nodes: float = 0.0
        self._radar_cat_cache: dict[str, tuple[int, torch.Tensor]] = {}
        self.last_unique_unfolded_tokens: float = 0.0

        # Active unfolded slice (optional, used by standard Cache.update() without query hooks)
        self._active_unfolded_k: torch.Tensor | None = None
        self._active_unfolded_v: torch.Tensor | None = None
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None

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

    def _archive_block(
        self,
        k_lab_blk: torch.Tensor,
        v_blk: torch.Tensor,
        k_pre_blk: torch.Tensor,
        pos_blk: torch.Tensor,
        *,
        mean_pos_override: float | None = None,
    ) -> None:
        """Archive one completed B-token block into cold 3-bit KIVI + clean 4-bit IR radar."""
        B_blk = k_lab_blk.shape[2]
        assert B_blk == self.config.block_size
        dev = k_lab_blk.device
        ir_m = self.ir_mask.to(device=dev)

        # 1. Pack cold shadow (3-bit KIVI by default; lossless if cold_bits=None/16).
        # Store ONLY content-frame blocks when rebase_positions=True to avoid duplicating cold K/V.
        if self.config.rebase_positions:
            self.cold_blocks_pre.append(
                pack_kivi_groupwise(
                    k_pre_blk,
                    v_blk,
                    n_bits=self.config.cold_bits,
                    group_size=self.config.kivi_group_size,
                    offload_to_cpu=self.config.offload_cold_to_cpu,
                )
            )
        else:
            self.cold_blocks.append(
                pack_kivi_groupwise(
                    k_lab_blk,
                    v_blk,
                    n_bits=self.config.cold_bits,
                    group_size=self.config.kivi_group_size,
                    offload_to_cpu=self.config.offload_cold_to_cpu,
                )
            )

        # 2. Clean 4-bit pre-RoPE IR centroid (Gate 15/16A/17D exact formula)
        kp_f = k_pre_blk.float()
        kp_ir = torch.where(ir_m.view(1, 1, 1, self.head_dim), kp_f, torch.zeros_like(kp_f))
        norms = kp_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        c_pre = (kp_ir / norms).mean(dim=2, keepdim=True) * norms.mean(dim=2, keepdim=True)
        c_pre_q = quantize_4bit_clean(c_pre, mask=ir_m, mode="nearest").float()
        self.radar_centroids_pre.append(c_pre_q)

        mean_pos = float(pos_blk.float().mean().item()) if mean_pos_override is None else float(mean_pos_override)
        self.block_mean_pos.append(mean_pos)
        if self.inv_freq is not None:
            cos_b, sin_b = rope_cos_sin(
                self.inv_freq.to(device=dev),
                torch.tensor([mean_pos], device=dev, dtype=torch.float32),
            )
            rot_d = int(cos_b.shape[-1])
            c_lab = apply_rope(c_pre, cos_b.view(1, 1, 1, rot_d), sin_b.view(1, 1, 1, rot_d))
        else:
            c_lab = c_pre
        c_lab_q = quantize_4bit_clean(c_lab, mask=ir_m, mode="nearest").float()
        self.radar_centroids_lab.append(c_lab_q)

        # 3. Clean Pre-RoPE IR Bounding Envelope (content_ir_box or early lexical layers of depth_adaptive_ir)
        if self.use_ir_envelope:
            nb = self.envelope_bits
            k_min_pre = quantize_nbit_clean(kp_ir.amin(dim=2, keepdim=True), mask=ir_m, n_bits=nb, mode="floor").float()
            k_max_pre = quantize_nbit_clean(kp_ir.amax(dim=2, keepdim=True), mask=ir_m, n_bits=nb, mode="ceil").float()
            self.radar_box_min_pre.append(k_min_pre)
            self.radar_box_max_pre.append(k_max_pre)
            if self.inv_freq is not None:
                kp_ir_mp = apply_rope(kp_ir, cos_b.view(1, 1, 1, rot_d), sin_b.view(1, 1, 1, rot_d))
            else:
                kp_ir_mp = kp_ir
            k_min_lab = quantize_nbit_clean(kp_ir_mp.amin(dim=2, keepdim=True), mask=ir_m, n_bits=nb, mode="floor").float()
            k_max_lab = quantize_nbit_clean(kp_ir_mp.amax(dim=2, keepdim=True), mask=ir_m, n_bits=nb, mode="ceil").float()
            self.radar_box_min.append(k_min_lab)
            self.radar_box_max.append(k_max_lab)
        elif self.radar_mode == "content_ir_box":
            k_min_q = quantize_4bit_clean(kp_ir.amin(dim=2, keepdim=True), mask=ir_m, mode="floor").float()
            k_max_q = quantize_4bit_clean(kp_ir.amax(dim=2, keepdim=True), mask=ir_m, mode="ceil").float()
            self.radar_box_min.append(k_min_q)
            self.radar_box_max.append(k_max_q)

        self.archived_tokens += B_blk
        self._ivf_index = None  # invalidate lazy IVF cache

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

        if positions is None:
            pos = torch.arange(
                self.total_tokens, self.total_tokens + L_new, device=dev, dtype=torch.float32
            )
        else:
            pos = positions.detach().to(device=dev, dtype=torch.float32).reshape(-1)
            if pos.numel() != L_new:
                pos = torch.arange(
                    self.total_tokens, self.total_tokens + L_new, device=dev, dtype=torch.float32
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
                c, s = rope_cos_sin(self.inv_freq.to(device=dev), pos)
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
            pw_n = pos[rem_start:]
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

        # 3. Evict complete B-token blocks past sliding window W (global layers only)
        if self.is_global and self.k_window is not None:
            B_blk = self.config.block_size
            W = self.config.window_size
            w_len = int(self.k_window.shape[2])
            if w_len >= W + B_blk:
                n_evict_blocks = (w_len - W) // B_blk
                evict_toks = n_evict_blocks * B_blk
                assert self.v_window is not None and self.k_window_pre is not None and self.window_positions is not None
                # Single batched GPU->CPU mean_pos transfer for all evicted blocks (zero per-block syncs!)
                mean_pos_list = (
                    self.window_positions[:evict_toks].float().reshape(n_evict_blocks, B_blk).mean(dim=1).tolist()
                )
                for b_i in range(n_evict_blocks):
                    s0 = b_i * B_blk
                    s1 = s0 + B_blk
                    self._archive_block(
                        self.k_window[:, :, s0:s1, :],
                        self.v_window[:, :, s0:s1, :],
                        self.k_window_pre[:, :, s0:s1, :],
                        self.window_positions[s0:s1],
                        mean_pos_override=mean_pos_list[b_i],
                    )
                self.k_window = self.k_window[:, :, evict_toks:, :].contiguous().clone()
                self.v_window = self.v_window[:, :, evict_toks:, :].contiguous().clone()
                self.k_window_pre = self.k_window_pre[:, :, evict_toks:, :].contiguous().clone()
                self.window_positions = self.window_positions[evict_toks:].contiguous().clone()

    def _cat_radar_list(self, key: str, items: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        """Amortized O(1) incremental concatenation of per-block radar tensors along dim=2."""
        n = len(items)
        cached = self._radar_cat_cache.get(key)
        if cached is not None:
            n_prev, t_prev = cached
            if n_prev == n and t_prev.device == device:
                return t_prev
            if n_prev < n and t_prev.device == device:
                tail = torch.cat(items[n_prev:], dim=2).to(device=device)
                t_new = torch.cat([t_prev, tail], dim=2)
                self._radar_cat_cache[key] = (n, t_new)
                return t_new
        t_full = torch.cat(items, dim=2).to(device=device)
        self._radar_cat_cache[key] = (n, t_full)
        return t_full

    @staticmethod
    def _unpack_unique_blocks(
        source_list: list[PackedKIVIBlock],
        uniq_ids: list[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batched dequantization of unique cold blocks -> [B, n_kv, U_uniq, B_blk, d_h]."""
        first = source_list[uniq_ids[0]]
        if first.n_bits is None or first.n_bits >= 16:
            ks = [source_list[bid].k_exact for bid in uniq_ids]
            vs = [source_list[bid].v_exact for bid in uniq_ids]
            k_stack = torch.stack(ks, dim=2).to(device=device, dtype=dtype)  # type: ignore[arg-type]
            v_stack = torch.stack(vs, dim=2).to(device=device, dtype=dtype)  # type: ignore[arg-type]
            return k_stack, v_stack

        # Single vectorized KIVI dequantization across all U_uniq blocks (avoids U_uniq kernel launches!)
        blks = [source_list[bid] for bid in uniq_ids]
        kc = torch.stack([b.k_codes for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        kmin = torch.stack([b.k_min for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        ksc = torch.stack([b.k_scale for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        B_b, n_kv, U_u, n_g, g_eff, d_h = kc.shape
        k_rec = (kc * ksc + kmin).reshape(B_b, n_kv, U_u, n_g * g_eff, d_h)
        if first.k_pad > 0:
            k_rec = k_rec[:, :, :, : first.n_tokens, :]

        vc = torch.stack([b.v_codes for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        vmin = torch.stack([b.v_min for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        vsc = torch.stack([b.v_scale for b in blks], dim=2).to(device=device, dtype=torch.float32)  # type: ignore[arg-type]
        v_rec = vc * vsc + vmin
        return k_rec.to(dtype=dtype), v_rec.to(dtype=dtype)

    def _ensure_ivf(self, device: torch.device) -> SphericalIVFIndex | None:
        if self.config.index_mode != "ivf":
            return None
        n_b = self.num_archived_blocks
        if n_b <= self.config.ivf_clusters:
            return None
        if self._ivf_index is not None and self._ivf_built_blocks == n_b:
            return self._ivf_index
        # Build Level-1 IVF over batch-0 content-frame IR centroids [n_kv, N_b, D_ir]
        ir_m = self.ir_mask.to(device=device)
        c_all = torch.cat(self.radar_centroids_pre, dim=2)[0].to(device=device)  # [n_kv, N_b, d_h]
        feats = c_all[:, :, ir_m]
        self._ivf_index = SphericalIVFIndex.build(
            feats, num_clusters=self.config.ivf_clusters, n_iters=10
        )
        self._ivf_built_blocks = n_b
        return self._ivf_index

    def select_blocks(
        self,
        q_lab: torch.Tensor,
        *,
        q_pre: torch.Tensor | None = None,
        scaling: float = 1.0,
        k_unfold: int | None = None,
    ) -> torch.Tensor:
        """Score archived blocks using the audited radar and return top-k block indices.

        Parameters
        ----------
        q_lab:
            Query states ``[B, n_q, L_q, d_h]`` (with RoPE applied).
        q_pre:
            Pre-RoPE query states ``[B, n_q, L_q, d_h]`` (used for content-frame re-basing,
            content-IR box radar, and Semantic IVF Level-1 probing).

        Returns
        -------
        top_blk:
            Block indices of shape ``[B, n_kv, L_q, k_eff]`` (chronologically sorted when
            ``rebase_positions=True``).
        """
        n_b = self.num_archived_blocks
        B_batch, n_q, L_q, d_h = q_lab.shape
        dev = q_lab.device
        n_kv = int(self.radar_centroids_lab[0].shape[1])
        n_groups = max(1, n_q // n_kv)
        k_req = self.config.k_unfold if k_unfold is None else int(k_unfold)
        k_eff = min(k_req, n_b)

        if k_eff == 0:
            return torch.empty((B_batch, n_kv, L_q, 0), dtype=torch.long, device=dev)
        if k_eff >= n_b:
            idx = torch.arange(n_b, device=dev, dtype=torch.long).view(1, 1, 1, n_b)
            return idx.expand(B_batch, n_kv, L_q, n_b).contiguous()

        q_lab_g = q_lab.float().reshape(B_batch, n_kv, n_groups, L_q, d_h)
        q_pre_g = q_pre.float().reshape(B_batch, n_kv, n_groups, L_q, d_h) if q_pre is not None else q_lab_g

        if self.radar_mode == "exact_oracle":
            # Exact max-over-block inner product against stored cold keys (upper-bound ceiling)
            scores_list = []
            for bi in range(n_b):
                blk = self.cold_blocks_pre[bi] if self.config.rebase_positions else self.cold_blocks[bi]
                k_b, _ = unpack_kivi_groupwise(blk, device=dev, dtype=torch.float32)
                q_use = q_pre_g if self.config.rebase_positions else q_lab_g
                sc_b = torch.einsum("bhgld,bhtd->bhglt", q_use, k_b) * scaling
                scores_list.append(sc_b.amax(dim=(2, 4)))  # [B, n_kv, L_q]
            blk_score = torch.stack(scores_list, dim=-1)  # [B, n_kv, L_q, N_b]
        elif self.use_ir_envelope and len(self.radar_box_min) == n_b:
            if self.config.rebase_positions and len(self.radar_box_min_pre) == n_b:
                k_min = self._cat_radar_list("box_min_pre", self.radar_box_min_pre, dev)
                k_max = self._cat_radar_list("box_max_pre", self.radar_box_max_pre, dev)
                q_use = q_pre_g
            else:
                k_min = self._cat_radar_list("box_min", self.radar_box_min, dev)
                k_max = self._cat_radar_list("box_max", self.radar_box_max, dev)
                q_use = q_lab_g
            qp = F.relu(q_use).reshape(B_batch, n_kv, n_groups * L_q, d_h)
            qn = q_use.reshape(B_batch, n_kv, n_groups * L_q, d_h) - qp
            blk_score = (
                (torch.matmul(qp, k_max.transpose(-2, -1)) + torch.matmul(qn, k_min.transpose(-2, -1)))
                .reshape(B_batch, n_kv, n_groups, L_q, n_b)
                * scaling
            ).amax(dim=2)
        elif self.radar_mode == "content_ir_box" and len(self.radar_box_min) == n_b:
            k_min = self._cat_radar_list("box_min", self.radar_box_min, dev)  # [B, n_kv, N_b, d_h]
            k_max = self._cat_radar_list("box_max", self.radar_box_max, dev)
            qp = F.relu(q_pre_g).reshape(B_batch, n_kv, n_groups * L_q, d_h)
            qn = q_pre_g.reshape(B_batch, n_kv, n_groups * L_q, d_h) - qp
            blk_score = (
                (torch.matmul(qp, k_max.transpose(-2, -1)) + torch.matmul(qn, k_min.transpose(-2, -1)))
                .reshape(B_batch, n_kv, n_groups, L_q, n_b)
                * scaling
            ).amax(dim=2)
        else:
            # Audited default: clean 4-bit IR centroid radar (content-frame if rebasing, lab-frame otherwise)
            if self.config.rebase_positions:
                rad = self._cat_radar_list("cent_pre", self.radar_centroids_pre, dev)  # [B, n_kv, N_b, d_h]
                q_flat = q_pre_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                blk_score = (
                    torch.matmul(q_flat, rad.transpose(-2, -1)).reshape(B_batch, n_kv, n_groups, L_q, n_b) * scaling
                ).amax(dim=2)
            else:
                rad = self._cat_radar_list("cent_lab", self.radar_centroids_lab, dev)
                q_flat = q_lab_g.reshape(B_batch, n_kv, n_groups * L_q, d_h)
                blk_score = (
                    torch.matmul(q_flat, rad.transpose(-2, -1)).reshape(B_batch, n_kv, n_groups, L_q, n_b) * scaling
                ).amax(dim=2)

        # Optional Gate 16A Part 3 Semantic IVF pre-filter (active during decode / short query probes;
        # avoids redundant k-means rebuilds on every streaming prefill chunk)
        ivf = self._ensure_ivf(dev) if L_q <= 8 else None
        if ivf is not None and B_batch == 1:
            ir_m = self.ir_mask.to(device=dev)
            cand_mask, scanned = ivf.probe(q_pre_g[0, :, :, :, ir_m], n_probe=self.config.ivf_nprobe)
            self.last_ivf_scanned_nodes = scanned
            masked = blk_score.masked_fill(~cand_mask.unsqueeze(0), float("-inf"))
            # Safety fallback if probed clusters hold < k_eff blocks
            has_enough = (cand_mask.sum(dim=-1) >= k_eff).all()
            if bool(has_enough.item()):
                blk_score = masked
        else:
            self.last_ivf_scanned_nodes = float(n_b)

        top_blk = torch.topk(blk_score, k=k_eff, dim=-1).indices
        if self.config.rebase_positions:
            # Preserve chronological temporal ordering across re-based rotary positions
            top_blk = top_blk.sort(dim=-1).values
        return top_blk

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

        source_list = self.cold_blocks_pre if (content_frame or not self.cold_blocks) else self.cold_blocks
        # Dequantize only the union of unique block IDs referenced across heads/queries (vectorized!)
        uniq_t = torch.unique(top_blk)
        uniq_ids = uniq_t.tolist()
        k_stack, v_stack = self._unpack_unique_blocks(source_list, uniq_ids, device=device, dtype=dtype)
        self.last_unique_unfolded_tokens = float(k_eff * B_blk)

        # Single O(1) GPU lookup-table remap instead of O(U_uniq) kernel launches
        lut = torch.empty(len(source_list), dtype=torch.long, device=device)
        lut[uniq_t] = torch.arange(len(uniq_ids), dtype=torch.long, device=device)
        remapped = lut[top_blk]

        # Gather per (b, h, l, j)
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather selected cold blocks expanded by ``+-halo`` boundary tokens, deduplicated in ascending order.

        Returns ``(k_unf, v_unf, keep_mask)`` where ``keep_mask`` has shape ``[B, n_kv, L_q, U]``
        and masks invalid/duplicate seam-overlap tokens so softmax never double-counts any token.
        """
        B_batch, n_kv, L_q, k_eff = top_blk.shape
        B_blk = self.config.block_size
        n_b = self.num_archived_blocks
        n_arch = n_b * B_blk
        if k_eff == 0 or halo <= 0 or n_b == 0:
            k_unf, v_unf = self.unfold_blocks(top_blk, device=device, dtype=dtype, content_frame=content_frame)
            keep = torch.ones((B_batch, n_kv, L_q, int(k_unf.shape[3])), dtype=torch.bool, device=device)
            return k_unf, v_unf, keep

        h_eff = min(int(halo), B_blk)
        span = B_blk + 2 * h_eff
        offsets = torch.arange(-h_eff, B_blk + h_eff, device=device, dtype=torch.long)
        pos = top_blk.unsqueeze(-1) * B_blk + offsets.view(1, 1, 1, 1, span)  # [B, n_kv, L_q, k_eff, span]
        valid = (pos >= 0) & (pos < n_arch)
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

        source_list = self.cold_blocks_pre if (content_frame or not self.cold_blocks) else self.cold_blocks
        uniq_t = torch.unique(blk_ids)
        uniq_ids = uniq_t.tolist()
        k_stack, v_stack = self._unpack_unique_blocks(source_list, uniq_ids, device=device, dtype=dtype)
        self.last_unique_unfolded_tokens = float(keep.float().sum(dim=-1).mean().item())

        lut = torch.empty(len(source_list), dtype=torch.long, device=device)
        lut[uniq_t] = torch.arange(len(uniq_ids), dtype=torch.long, device=device)
        remapped_blk = lut[blk_ids]

        b_idx = torch.arange(B_batch, device=device).view(B_batch, 1, 1, 1)
        h_idx = torch.arange(n_kv, device=device).view(1, n_kv, 1, 1)
        k_unf = k_stack[b_idx, h_idx, remapped_blk, in_blk]  # [B, n_kv, L_q, U, d_h]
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
        """Return content-frame hot ``(k_sink_lab, k_window_pre, v_sw, S_len, W_len)`` for re-basing."""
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
        """Standard HuggingFace ``CacheLayerMixin.update`` entrypoint (works without hooks).

        Compatible with both Transformers 4.45+ (``cache_kwargs``) and 5.x (``kwargs``).
        Returns ``[prev_hot_kv | key_states]`` matching ``get_mask_sizes(L_new)`` exactly for
        the current step, while archiving completed exited blocks into the 3-bit KIVI cold
        archive + clean 4-bit IR radar for subsequent steps.
        """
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

    def crop(self, maximum_length: int) -> None:
        if maximum_length < 0:
            maximum_length = max(0, self.total_tokens + maximum_length)
        if maximum_length >= self.total_tokens:
            return
        if maximum_length <= self.archived_tokens:
            # Cannot crop inside already-archived blocks cleanly without reset
            self.reset()
            return
        keep_hot = maximum_length - self.archived_tokens
        s_len = 0 if self.k_sink is None else int(self.k_sink.shape[2])
        if keep_hot <= s_len:
            if self.k_sink is not None:
                self.k_sink = self.k_sink[:, :, :keep_hot, :].contiguous().clone()
                self.v_sink = self.v_sink[:, :, :keep_hot, :].contiguous().clone()  # type: ignore[index]
                self.k_sink_pre = self.k_sink_pre[:, :, :keep_hot, :].contiguous().clone()  # type: ignore[index]
            self.k_window = self.v_window = self.k_window_pre = self.window_positions = None
        else:
            w_keep = keep_hot - s_len
            if self.k_window is not None:
                self.k_window = self.k_window[:, :, :w_keep, :].contiguous().clone()
                self.v_window = self.v_window[:, :, :w_keep, :].contiguous().clone()  # type: ignore[index]
                self.k_window_pre = self.k_window_pre[:, :, :w_keep, :].contiguous().clone()  # type: ignore[index]
                self.window_positions = self.window_positions[:w_keep].contiguous().clone()  # type: ignore[index]
        self.total_tokens = maximum_length

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats == 1:
            return
        for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.repeat_interleave(repeats, dim=0))
        self._radar_cat_cache.clear()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for attr in ("k_sink", "v_sink", "k_sink_pre", "k_window", "v_window", "k_window_pre"):
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.index_select(0, indices.to(t.device)))
        self._radar_cat_cache.clear()

    def extract_ir_centroids(self, *, content_frame: bool = True) -> torch.Tensor | None:
        """Export stacked IR centroids ``[B, n_kv, N_b, d_h]`` for Gate 18 PortableVault."""
        src = self.radar_centroids_pre if content_frame else self.radar_centroids_lab
        if not src:
            return None
        return torch.cat(src, dim=2).detach().cpu()

    def memory_bytes(self) -> dict[str, int]:
        """Honest per-layer byte accounting separating theoretical packed vs. actual resident storage."""
        hot_kv = 0
        for t in (self.k_sink, self.v_sink, self.k_window, self.v_window):
            if t is not None:
                hot_kv += int(t.numel() * t.element_size())
        hot_pre_resident = 0
        for t in (self.k_sink_pre, self.k_window_pre, self.window_positions):
            if t is not None:
                hot_pre_resident += int(t.numel() * t.element_size())

        # Theoretical packed routing-index bytes (n_bits * active IR dims + 4B FP16 scale/min per block/head)
        n_b = self.num_archived_blocks
        n_kv = int(self.k_sink.shape[1]) if self.k_sink is not None else 0
        b_sz = int(self.k_sink.shape[0]) if self.k_sink is not None else 1
        n_ir = int(self.ir_mask.sum().item())
        if self.use_ir_envelope:
            radar_bytes_per_blk = 2 * (math.ceil(n_ir * self.envelope_bits / 8.0) + 4)
        else:
            radar_bytes_per_blk = (n_ir + 1) // 2 + 4
            if self.radar_mode == "content_ir_box":
                radar_bytes_per_blk *= 2
        radar_bytes = b_sz * n_kv * n_b * radar_bytes_per_blk

        # Actual resident PyTorch metadata tensors (FP32 prototype buffers)
        radar_resident = 0
        for lst in (
            self.radar_centroids_pre,
            self.radar_centroids_lab,
            self.radar_box_min,
            self.radar_box_max,
            self.radar_box_min_pre,
            self.radar_box_max_pre,
        ):
            for t in lst:
                radar_resident += int(t.numel() * t.element_size())

        all_cold = self.cold_blocks + self.cold_blocks_pre
        cold_packed = sum(blk.theoretical_packed_bytes for blk in all_cold)
        cold_resident = sum(blk.resident_tensor_bytes for blk in all_cold)
        native_bf16 = b_sz * n_kv * self.total_tokens * self.head_dim * 2 * 2  # K+V in BF16 (2B)

        return {
            "hot_kv_bytes": hot_kv,
            "hot_pre_resident_bytes": hot_pre_resident,
            "radar_bytes": radar_bytes,
            "radar_resident_bytes": radar_resident,
            "cold_packed_bytes": cold_packed,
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
        env_cut = (
            int(math.ceil(num_layers * max(0.0, min(1.0, float(self.fold_config.envelope_layer_frac))) - 1e-9))
            if resolved_radar == "depth_adaptive_ir"
            else 0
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
                use_ir_envelope=(resolved_radar == "depth_adaptive_ir" and li < env_cut),
                envelope_bits=self.fold_config.envelope_bits,
            )
            for li in range(num_layers)
        ]
        super().__init__(layers=layers)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        config: FoldKVConfig | None = None,
        **kwargs: Any,
    ) -> "FoldKVCache":
        """Construct a properly configured ``FoldKVCache`` automatically from any HF CausalLM."""
        if config is None:
            cfg = FoldKVConfig(**kwargs)
        elif kwargs:
            merged = config.to_dict()
            merged.update(kwargs)
            cfg = FoldKVConfig(**merged)
        else:
            cfg = config

        spec = inspect_model(model, block_size=cfg.block_size)
        inv_freq = extract_inv_freq(model)
        return cls(
            num_layers=spec.num_layers,
            head_dim=spec.head_dim,
            config=cfg,
            inv_freq=inv_freq,
            has_qk_norm=spec.has_qk_norm,
            is_mla=spec.is_mla,
            global_layer_indices=spec.global_layer_indices,
            model_spec=spec,
        )

    def get_layer(self, layer_idx: int) -> FoldKVLayer:
        return self.layers[layer_idx]  # type: ignore[return-value]

    def memory_stats(self) -> dict[str, Any]:
        """Aggregate honest whole-cache byte accounting across all layers."""
        agg = {
            "hot_kv_bytes": 0,
            "hot_pre_resident_bytes": 0,
            "radar_bytes": 0,
            "radar_resident_bytes": 0,
            "cold_packed_bytes": 0,
            "cold_resident_bytes": 0,
            "native_bf16_bytes": 0,
        }
        archived_blocks = 0
        for layer in self.layers:
            assert isinstance(layer, FoldKVLayer)
            m = layer.memory_bytes()
            for k in agg:
                agg[k] += m[k]
            archived_blocks = max(archived_blocks, layer.num_archived_blocks)

        hot_total = agg["hot_kv_bytes"] + agg["radar_bytes"]
        whole_packed = hot_total + agg["cold_packed_bytes"]
        total_resident = (
            agg["hot_kv_bytes"]
            + agg["hot_pre_resident_bytes"]
            + agg["radar_resident_bytes"]
            + agg["cold_resident_bytes"]
        )
        native = max(agg["native_bf16_bytes"], 1)
        return {
            "seq_len": self.get_seq_length(),
            "archived_blocks_per_layer": archived_blocks,
            "resolved_radar_mode": self.resolved_radar_mode,
            "index_mode": self.fold_config.index_mode,
            "rebase_positions": self.fold_config.rebase_positions,
            "native_bf16_mib": agg["native_bf16_bytes"] / (1024.0**2),
            "hot_total_mib": hot_total / (1024.0**2),
            "hot_pre_resident_mib": agg["hot_pre_resident_bytes"] / (1024.0**2),
            "radar_index_mib": agg["radar_bytes"] / (1024.0**2),
            "radar_resident_mib": agg["radar_resident_bytes"] / (1024.0**2),
            "cold_packed_mib": agg["cold_packed_bytes"] / (1024.0**2),
            "cold_resident_mib": agg["cold_resident_bytes"] / (1024.0**2),
            "total_resident_mib": total_resident / (1024.0**2),
            "hot_compression_ratio": float(native) / max(float(hot_total), 1.0),
            "whole_cache_compression_ratio": float(native) / max(float(whole_packed), 1.0),
        }
