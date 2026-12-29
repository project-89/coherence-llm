"""Unified Pure-Geometry Long-Context Reasoning Engine over ``FoldKVCache`` (Goal B: B1 + B2 + B3).

Fuses our audited pure-geometry reasoning primitives directly onto ``FoldKVCache``'s already-indexed
Pre-RoPE IR radar & 3-bit KIVI cold archive — ZERO full-document ``DynamicCache`` re-prefill,
ZERO ``FoldKVCache`` mutation, ZERO neural networks/training/backpropagation, ZERO oracle span
boundaries, and ZERO text/regex routing:

  - **Phase B1 (Two-Stage Zero-Re-Prefill FoldKV Wavefront Relay):**
      * **Stage 1 (`O(N_b)` Global Read-Only Radar):** Runs ONE lightweight forward pass of
        ``probe_ids`` inside ``cache.read_only_probe()`` (zero cache mutation, ``O(1)`` VRAM
        independent of document length ``16K -> 262K``) to capture contextualized pre-RoPE
        ``(q_pre, k_pre)``, then scores BOTH asymmetric ``Q·K`` (``score_probe_blocks``) and
        symmetric entity-identity ``K·K`` (``score_probe_keys``) over ``FoldKVCache``'s archived
        Pre-RoPE IR sub-block radar + trailing sliding window using Boltzmann Gibbs weighting
        ``softmax(beta * z_bath)`` + temporal-``q75`` sink subtraction. Pulls Top-``M`` (``<= 16``)
        unvisited candidate blocks.
      * **Stage 2 (`O(1)` Exact-Token ``Q2`` Induction Lock):** Assembles ONLY those ``<= 16``
        candidate blocks (``~600`` tokens constant regardless of document length!) inside
        ``cache.bypass()`` and runs exact token-level ``layer_sinkfree_energy`` across discovered
        ``Q2`` induction layers to lock the exact rank-1 bridge hop and measure exact physical
        ``(PR, M_coh, raw_peak)``.
  - **Phase B2 (Uncertainty-Driven Test-Time Compute via ``PR`` & Coherence Margin):**
      * Sharp single-basin lock (high ``M_coh``, low ``PR``) -> skips silent ``Q3`` deliberation
        (zero wasted compute) and halts Wavefront Relay automatically when raw ``Q2`` peak drops
        at terminal leaves.
      * Multi-basin competition / adversarial negation (low ``M_coh`` or high ``PR``) -> escalates
        ONLY the top competing candidate blocks into Mirror-Symmetric Silent ``Q3`` Deliberation
        (``deliberate_mirror_clean_desk``) to cancel primacy/recency sinks and permanently evict
        negated distractors from Wave 2+.
  - **Phase B3 (Causal Coherence-Boundary Phase-Shift Segmentation & Cold-Archive Boundary Snapping):**
      * ``compute_coherence_boundaries``: strictly causal online semantic phase-shift segmentation
        purely from pre-RoPE IR key local cosine similarity drops (bounded ``[b_min, b_max]``).
      * ``snap_block_to_coherence_boundaries``: unpacks only ``{b-1, b, b+1}`` from ``FoldKVCache``
        to snap blind fixed-block edges outward to the nearest local IR phase-shift troughs so
        seam-split clauses remain intact without oracle boundaries or text inspection.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from coherence_llm.living.anatomy_bands import (
    BandDiscoveryReport,
    discover_living_bands,
)
from coherence_llm.living.controller import get_eos_ids
from coherence_llm.living.deliberation import (
    MirrorDeliberationResult,
    deliberate_mirror_clean_desk,
)
from coherence_llm.living.kernels import layer_sinkfree_energy
from coherence_llm.living.sdpa import (
    LIVING_SDPA_STATE,
    attach_living_reasoning,
    reset_living_sdpa_state,
)
from coherence_llm.memory.fold_cache import FoldKVCache
from coherence_llm.memory.hooks import _apply_optional_qk_norm, attach_fold_memory
from coherence_llm.model_adapter import get_attention_module, get_transformer_layers


# ==============================================================================
# PHASE B3: CAUSAL COHERENCE-BOUNDARY (PHASE-SHIFT) SEGMENTATION & SNAPPING
# ==============================================================================


def compute_coherence_boundaries(
    k_pre_ir: torch.Tensor | np.ndarray,
    *,
    doc_start: int = 0,
    pre_cut: int | None = None,
    b_min: int = 16,
    b_max: int = 48,
    win: int = 4,
    z_thresh: float = 0.8,
) -> list[tuple[int, int]]:
    """Strictly causal semantic phase-shift segmentation purely from pre-RoPE IR keys ``[T, D]``.

    At each token ``t``, computes the strictly causal local cosine similarity between adjacent
    past windows ``mean(k[t - 2*win : t - win])`` and ``mean(k[t - win : t])`` (zero future tokens).
    Maintains running causal Welford mean/std of cosine similarities and emits a boundary whenever
    a segment has length ``>= b_min`` and coherence drops below ``mu_c - z_thresh * std_c``
    (or hits ``b_max``). Returns contiguous ascending spans covering ``[doc_start, pre_cut)``.
    """
    if isinstance(k_pre_ir, torch.Tensor):
        arr = k_pre_ir.detach().float().cpu().numpy()
    else:
        arr = np.asarray(k_pre_ir, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D k_pre_ir [T, D], got shape {arr.shape}")
    T = int(arr.shape[0])
    ds = max(0, int(doc_start))
    pc = T if pre_cut is None else min(T, max(ds, int(pre_cut)))
    if pc <= ds:
        return []
    b_min_i = max(2, int(b_min))
    b_max_i = max(b_min_i, int(b_max))
    w = max(1, int(win))

    sub = arr[ds:pc]
    L = int(sub.shape[0])
    if L <= b_min_i:
        return [(ds, pc)]

    csum = np.zeros((L + 1, sub.shape[1]), dtype=np.float64)
    np.cumsum(sub, axis=0, out=csum[1:])

    spans: list[tuple[int, int]] = []
    seg_start = 0
    c_count = 0
    c_mean = 0.0
    c_m2 = 0.0

    for t in range(1, L):
        c_val: float | None = None
        if t >= 2 * w:
            v_prev = csum[t - w] - csum[t - 2 * w]
            v_curr = csum[t] - csum[t - w]
            n_p = float(np.linalg.norm(v_prev))
            n_c = float(np.linalg.norm(v_curr))
            if n_p > 1e-9 and n_c > 1e-9:
                c_val = float(np.dot(v_prev, v_curr) / (n_p * n_c))

        seg_len = t - seg_start
        cut_here = False
        if seg_len >= b_max_i:
            cut_here = True
        elif seg_len >= b_min_i and c_val is not None and c_count >= 4:
            std = math.sqrt(max(c_m2 / float(c_count), 1e-12))
            if c_val < (c_mean - float(z_thresh) * std):
                cut_here = True

        # Update causal Welford statistics AFTER the cut decision (strict causality)
        if c_val is not None:
            c_count += 1
            delta = c_val - c_mean
            c_mean += delta / float(c_count)
            c_m2 += delta * (c_val - c_mean)

        if cut_here:
            spans.append((ds + seg_start, ds + t))
            seg_start = t

    if seg_start < L:
        if spans and (L - seg_start) < max(4, b_min_i // 2) and ((ds + L) - spans[-1][0]) <= b_max_i + w:
            spans[-1] = (spans[-1][0], ds + L)
        else:
            spans.append((ds + seg_start, ds + L))
    return spans


@torch.no_grad()
def snap_block_to_coherence_boundaries(
    cache: FoldKVCache,
    block_idx: int,
    doc_len: int,
    *,
    probe_layers: Sequence[int],
    max_snap: int = 12,
    win: int = 4,
) -> tuple[int, int]:
    """Snap a blind fixed-size block ``block_idx`` outward to local pre-RoPE IR phase-shift troughs.

    Unpacks ONLY ``{block_idx - 1, block_idx, block_idx + 1}`` from ``cache`` (read-only, zero mutation),
    measures local IR key cosine drops inside ``±max_snap`` around the left and right block edges,
    and snaps each edge outward to the sharpest local semantic phase shift.
    """
    S = int(cache.fold_config.sink_tokens)
    B_blk = int(cache.fold_config.block_size)
    s_raw = S + int(block_idx) * B_blk
    e_raw = min(int(doc_len), s_raw + B_blk)
    if s_raw >= e_raw or max_snap <= 0:
        return max(S, s_raw), max(S, e_raw)

    n_b_max = 0
    for li in probe_layers:
        layer = cache.get_layer(int(li))
        if not layer.is_dense_override and layer.is_global:
            w_len = 0 if layer.k_window_pre is None else int(layer.k_window_pre.shape[2])
            n_tot_l = layer.num_archived_blocks + ((w_len + B_blk - 1) // B_blk if w_len > 0 else 0)
            n_b_max = max(n_b_max, n_tot_l)

    if n_b_max == 0:
        return s_raw, e_raw

    has_left = block_idx > 0
    has_right = (block_idx + 1) < n_b_max and e_raw < int(doc_len)
    blk_list: list[int] = []
    if has_left:
        blk_list.append(block_idx - 1)
    blk_list.append(block_idx)
    if has_right:
        blk_list.append(block_idx + 1)

    base_offset = S + blk_list[0] * B_blk
    cos_profiles: list[np.ndarray] = []
    w = max(2, int(win))
    # Cap at 6 evenly spaced probe layers for fast O(1) snapping
    snap_layers = list(probe_layers)
    if len(snap_layers) > 6:
        step = max(1, len(snap_layers) // 6)
        snap_layers = snap_layers[::step][:6]

    for li in snap_layers:
        layer = cache.get_layer(int(li))
        k_span = layer.unpack_span_pre_ir(blk_list, device=torch.device("cpu"))
        if k_span is None or int(k_span.shape[0]) < 2 * w + 1:
            continue
        arr = k_span.numpy().astype(np.float64, copy=False)
        T_s = int(arr.shape[0])
        csum = np.zeros((T_s + 1, arr.shape[1]), dtype=np.float64)
        np.cumsum(arr, axis=0, out=csum[1:])
        prof = np.ones(T_s, dtype=np.float64)
        for t in range(w, T_s - w + 1):
            vl = csum[t] - csum[t - w]
            vr = csum[t + w] - csum[t]
            nl = float(np.linalg.norm(vl))
            nr = float(np.linalg.norm(vr))
            if nl > 1e-9 and nr > 1e-9:
                prof[t] = float(np.dot(vl, vr) / (nl * nr))
        cos_profiles.append(prof)

    if not cos_profiles:
        return s_raw, e_raw

    min_len = min(len(p) for p in cos_profiles)
    mean_prof = np.mean([p[:min_len] for p in cos_profiles], axis=0)

    local_s = s_raw - base_offset
    local_e = min(min_len, e_raw - base_offset)

    s_out = s_raw
    if has_left:
        lo_l = max(w, local_s - int(max_snap))
        hi_l = min(min_len - w, local_s)
        if lo_l <= hi_l:
            window_l = mean_prof[lo_l : hi_l + 1]
            best_rel = int(np.argmin(window_l))
            if float(window_l[best_rel]) + 1e-4 < float(mean_prof[min(local_s, min_len - 1)]):
                s_out = max(S, base_offset + lo_l + best_rel)

    e_out = e_raw
    if has_right:
        lo_r = max(w, local_e)
        hi_r = min(min_len - w, local_e + int(max_snap))
        if lo_r <= hi_r:
            window_r = mean_prof[lo_r : hi_r + 1]
            best_rel = int(np.argmin(window_r))
            if float(window_r[best_rel]) + 1e-4 < float(mean_prof[min(local_e, min_len - 1)]):
                e_out = min(int(doc_len), base_offset + lo_r + best_rel)

    return s_out, e_out


# ==============================================================================
# PHASE B1 + B2: BOLTZMANN SINK-FREE PRE-ROPE RADAR ENERGY & PR TELEMETRY
# ==============================================================================


def fold_probe_layer_energies(
    scores_l: torch.Tensor | np.ndarray,
    *,
    excluded: set[int] | None = None,
    head_agg: str = "top2",
    pad: int = 1,
    z_thresh: float = 1.5,
    boltzmann_beta: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless Boltzmann sink-free ``(unicity_energy, basin_energy)`` for ONE layer ``[H, L_p, N_tot]``.

    1. Bath-standardizes each ``(h, u)`` row over unexcluded blocks to dimensionless z-scores (exact
       scale/shift invariance across head norms and document lengths).
    2. Transforms z-scores into Boltzmann Gibbs probabilities ``p = softmax(beta * z)`` over unexcluded
       blocks (restoring exponential peak separation between true matches and Gaussian bath noise).
    3. Applies temporal-``q75`` sink subtraction across probe tokens ``u`` + sparse head aggregation
       (``top2`` / ``max`` / ``mean``) canceling persistent magnet/hub blocks.
    4. Emits BOTH:
       - ``unicity_energy``: ``pad``-aware ``sharpness^4`` weighted energy (razor-sharp 1-to-1 lock,
         immune to seam-split self-cancellation when ``pad=1``).
       - ``basin_energy``: concentration-weighted multi-basin probability excess capturing ``m = 1..0.25*N``
         competing records cleanly in adversarial negation / multi-value regimes.
    """
    if isinstance(scores_l, torch.Tensor):
        arr = scores_l.detach().float().cpu().numpy()
    else:
        arr = np.asarray(scores_l, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected scores_l shape [H, L_p, N_tot], got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    H, Lp, nb = arr.shape
    excluded = excluded or set()
    if nb == 0 or Lp == 0 or H == 0:
        z0 = np.zeros(nb, dtype=np.float64)
        return z0, z0.copy()

    avail = np.ones(nb, dtype=bool)
    for ex in excluded:
        if 0 <= ex < nb:
            avail[ex] = False
    n_avail = int(avail.sum())
    if n_avail == 0:
        z0 = np.zeros(nb, dtype=np.float64)
        return z0, z0.copy()
    if n_avail == 1:
        one = np.where(avail, 1.0, 0.0).astype(np.float64)
        return one, one.copy()

    # 1. Robust dimensionless per-(h, u) bath z-score (median + MAD) over unexcluded blocks ONLY.
    #    Using median/MAD (with std fallback for degenerate discrete ties) prevents m = 8..16 true
    #    competing records from inflating the bath scale and masking themselves!
    sub_av = arr[:, :, avail].astype(np.float64, copy=False)  # [H, Lp, n_avail]
    med = np.median(sub_av, axis=-1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(sub_av - med), axis=-1, keepdims=True)
    std_raw = sub_av.std(axis=-1, keepdims=True)
    scale = np.where(mad > 1e-6, mad, np.maximum(std_raw, 1e-6))
    z_av = np.clip((sub_av - med) / scale, -20.0, 20.0)

    # 2. Signal 1 (unicity_e): Boltzmann Gibbs probabilities p = softmax(beta * z_std) for razor-sharp 1-to-1 lock
    #    Signal 2 (basin_e): Robust bath-standardized Boltzmann + MAD z-excess (noise-immune AND zero 1/m loss!)
    beta = max(0.25, float(boltzmann_beta))
    logits = beta * z_av
    logits = logits - logits.max(axis=-1, keepdims=True)
    p_av = np.exp(logits)
    p_av = p_av / np.maximum(p_av.sum(axis=-1, keepdims=True), 1e-12)
    p_full = np.zeros((H, Lp, nb), dtype=np.float64)
    p_full[:, :, avail] = p_av

    if Lp >= 4:
        bg_p = np.percentile(p_full, 75.0, axis=1, keepdims=True)
        bg_z = np.maximum(0.0, np.percentile(z_av, 75.0, axis=1, keepdims=True))
    else:
        bg_p = np.zeros((H, 1, nb), dtype=np.float64)
        bg_z = np.zeros((H, 1, n_avail), dtype=np.float64)
    dp = np.maximum(0.0, p_full - bg_p)
    dz_av = np.maximum(0.0, z_av - bg_z)

    if head_agg == "max":
        ev_p = dp.max(axis=0)
        ev_z_av = dz_av.max(axis=0)
    elif head_agg == "top2":
        k = min(2, H)
        ev_p = np.partition(dp, H - k, axis=0)[H - k :].mean(axis=0)
        ev_z_av = np.partition(dz_av, H - k, axis=0)[H - k :].mean(axis=0)
    elif head_agg == "mean":
        ev_p = dp.mean(axis=0)
        ev_z_av = dz_av.mean(axis=0)
    else:
        raise ValueError(f"Unsupported head_agg={head_agg!r}")

    ev_p[:, ~avail] = 0.0
    ev_z = np.zeros((Lp, nb), dtype=np.float64)
    ev_z[:, avail] = ev_z_av

    unicity_e = np.zeros(nb, dtype=np.float64)
    basin_e = np.zeros(nb, dtype=np.float64)
    pr_cap = max(2.0, 0.25 * float(n_avail))
    idx_all = np.arange(nb)

    zt = max(0.25, float(z_thresh))
    zt2 = zt * zt

    for u in range(Lp):
        # Signal 1: pad-aware sharpness^4 unicity energy on Boltzmann Gibbs probabilities
        vp = ev_p[u]
        vz = ev_z[u]
        top1_p = float(vp.max())
        top1_z = float(vz.max())
        if top1_p > 1e-12 and top1_z > 1e-9:
            act = (top1_z * top1_z) / (top1_z * top1_z + zt2)
            p_star = int(np.argmax(vp))
            if pad <= 0:
                tmp = vp.copy()
                tmp[p_star] = -1.0
                second = float(tmp[avail].max()) if n_avail > 1 else 0.0
            else:
                non_adj = avail & (np.abs(idx_all - p_star) > pad)
                second = float(vp[non_adj].max()) if non_adj.any() else 0.0
            sh = max(0.0, min(1.0, (top1_p - second) / (top1_p + 1e-12)))
            g = sh**4
            if g > 1e-12:
                unicity_e += (act * g) * vp

        # Signal 2: Robust MAD tail-excess energy (exact m-way symmetry without 1/m dilution; rejects flat noise!)
        ex = np.maximum(0.0, vz - zt)
        s1 = float(ex.sum())
        if s1 > 1e-9:
            # Square excess gently so genuine +5..+15 sigma records dominate +2 sigma random bath tails!
            ex2 = ex * ex
            s1_2 = float(ex2.sum())
            s2_2 = float(np.dot(ex2, ex2))
            pr_u = (s1_2 * s1_2) / max(s2_2, 1e-12)
            if pr_u < pr_cap:
                conc = max(0.0, 1.0 - pr_u / pr_cap)
                basin_e += conc * ex2

    return unicity_e, basin_e


def compute_energy_uncertainty(
    energy: np.ndarray,
    *,
    top_m: int = 32,
    pad: int = 1,
) -> tuple[float, float, float]:
    """Compute strictly causal ``(pr, margin, peak)`` from a nonnegative block energy vector.

    - ``pr``: Participation Ratio ``(sum p)^2 / sum(p^2)`` over top-``top_m`` positive blocks in ``[1, top_m]``.
    - ``margin``: ``pad``-aware normalized coherence gap ``(top1 - second_non_adj) / (top1 + eps)`` in ``[0, 1]``.
    - ``peak``: ``max(energy)``.
    """
    e = np.maximum(0.0, np.nan_to_num(np.asarray(energy, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    nb = len(e)
    if nb == 0:
        return 1.0, 1.0, 0.0
    peak = float(e.max())
    if peak <= 1e-12:
        return float(min(top_m, nb)), 0.0, 0.0

    p_star = int(np.argmax(e))
    if nb == 1:
        margin = 1.0
    elif pad <= 0:
        tmp = e.copy()
        tmp[p_star] = -1.0
        second = float(tmp.max())
        margin = max(0.0, min(1.0, (peak - second) / (peak + 1e-12)))
    else:
        mask = np.abs(np.arange(nb) - p_star) > pad
        second = float(e[mask].max()) if mask.any() else 0.0
        margin = max(0.0, min(1.0, (peak - second) / (peak + 1e-12)))

    k_m = min(int(top_m), nb)
    top_e = np.sort(e)[-k_m:]
    s1 = float(top_e.sum())
    s2 = float(np.dot(top_e, top_e))
    pr = (s1 * s1) / max(s2, 1e-12) if s1 > 1e-12 else float(k_m)
    return float(pr), float(margin), float(peak)


# ==============================================================================
# READ-ONLY PRE-ROPE (Q, K) CAPTURE & TASK-DISJOINT BAND DISCOVERY
# ==============================================================================


def _is_fold_attached(model: nn.Module) -> bool:
    layers = get_transformer_layers(model)
    if not layers:
        return False
    attn0 = get_attention_module(layers[0])
    return getattr(attn0.forward, "__name__", "") == "fold_forward"


@torch.no_grad()
def capture_probe_qk_pre(
    model: nn.Module,
    probe_seq_ids: Sequence[int],
    *,
    sink_len: int,
    probe_layers: Sequence[int],
    device: torch.device,
    cache: FoldKVCache | None = None,
) -> tuple[dict[int, tuple[torch.Tensor, float]], dict[int, torch.Tensor]]:
    """Run ONE lightweight read-only forward pass capturing exact pre-RoPE ``(q_pre, k_pre)``.

    - When ``cache is not None``: runs inside ``cache.read_only_probe()`` (attaching ``FoldKVCache``
      temporarily if not already attached) so probe tokens attend causally to the archived document
      with **strictly zero cache mutation** (``sink_len`` ignored; full ``probe_seq_ids`` captured).
    - When ``cache is None``: runs standalone ``use_cache=False`` and slices ``[sink_len :]``.
    Works identically on standard ``nn.Linear`` and ``v1.1`` ``PackedTQLinear`` models.
    """
    layers = get_transformer_layers(model)
    target_set = sorted(set(int(li) for li in probe_layers if 0 <= int(li) < len(layers)))
    slice_s = 0 if cache is not None else int(sink_len)
    if not target_set or len(probe_seq_ids) <= slice_s:
        return {}, {}

    q_cap: dict[int, tuple[torch.Tensor, float]] = {}
    k_cap: dict[int, torch.Tensor] = {}
    handles: list[Any] = []
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    n_q_cfg = int(getattr(text_cfg, "num_attention_heads", 0))
    d_h_cfg = int(getattr(text_cfg, "head_dim", 0))
    if d_h_cfg <= 0 and n_q_cfg > 0:
        d_h_cfg = int(getattr(text_cfg, "hidden_size", 0)) // n_q_cfg

    for li in target_set:
        attn = get_attention_module(layers[li])
        d_h = int(getattr(attn, "head_dim", d_h_cfg))
        scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(max(1, d_h))))

        def _make_q_hook(layer_idx: int, attn_mod: nn.Module, head_dim_l: int, scale_l: float):
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                B_b, T_s, _ = out.shape
                if T_s <= slice_s:
                    return
                q_t = out[:, slice_s:, :].view(B_b, T_s - slice_s, -1, head_dim_l).transpose(1, 2)
                if (hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None) or (
                    hasattr(attn_mod, "q_layernorm") and attn_mod.q_layernorm is not None
                ):
                    q_t, _ = _apply_optional_qk_norm(attn_mod, q_t, q_t[:, :1])
                q_cap[layer_idx] = (q_t.detach(), scale_l)

            return _hook

        def _make_k_hook(layer_idx: int, attn_mod: nn.Module, head_dim_l: int):
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                B_b, T_s, _ = out.shape
                if T_s <= slice_s:
                    return
                k_t = out[:, slice_s:, :].view(B_b, T_s - slice_s, -1, head_dim_l).transpose(1, 2)
                if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None) or (
                    hasattr(attn_mod, "k_layernorm") and attn_mod.k_layernorm is not None
                ):
                    _, k_t = _apply_optional_qk_norm(attn_mod, k_t[:, :1], k_t)
                k_cap[layer_idx] = k_t.detach()

            return _hook

        handles.append(attn.q_proj.register_forward_hook(_make_q_hook(li, attn, d_h, scaling)))
        handles.append(attn.k_proj.register_forward_hook(_make_k_hook(li, attn, d_h)))

    try:
        inp = torch.tensor([list(probe_seq_ids)], dtype=torch.long, device=device)
        if cache is None:
            model(input_ids=inp, use_cache=False)
        else:
            already_attached = _is_fold_attached(model)
            if already_attached:
                with cache.read_only_probe():
                    model(input_ids=inp, past_key_values=cache, use_cache=True)
            else:
                with attach_fold_memory(model, cache):
                    with cache.read_only_probe():
                        model(input_ids=inp, past_key_values=cache, use_cache=True)
    finally:
        for h in handles:
            h.remove()
    return q_cap, k_cap


@torch.no_grad()
def capture_probe_q_pre(
    model: nn.Module,
    probe_seq_ids: Sequence[int],
    *,
    sink_len: int,
    probe_layers: Sequence[int],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, float]]:
    """Backward-compatible helper returning only standalone ``q_pre`` capture."""
    q_cap, _ = capture_probe_qk_pre(
        model, probe_seq_ids, sink_len=sink_len, probe_layers=probe_layers, device=device, cache=None
    )
    return q_cap


@dataclass(frozen=True)
class FoldRadarBandReport:
    """Result of 1-time task-disjoint Q2/Q3 + FoldKV radar band discovery on any frozen CausalLM."""

    num_layers: int
    fold_q2_layers: tuple[int, ...]     # Broad multi-depth FoldKV radar layers (Stage 1 O(N_b))
    q2_layers: tuple[int, ...]          # Discovered sparse Q2 induction layers (Stage 2 O(1) lock)
    q3_layers: tuple[int, ...]          # Discovered order-balanced semantic Q3 layers (Mirror Delib)
    fold_q2_hits: tuple[int, ...]
    fold_q2_scores: tuple[float, ...]
    q3_scores: tuple[float, ...]
    discover_sec: float


@torch.no_grad()
def discover_fold_radar_layers(
    model: nn.Module,
    tokenizer: Any,
    *,
    k_fold_q2: int = 12,
    k_q2: int = 4,
    k_q3: int = 6,
    skip_layers: Sequence[int] = (),
    head_agg: str = "top2",
    discover_q3: bool = True,
) -> FoldRadarBandReport:
    """1-time task-disjoint discovery of ``Q2`` induction, ``Q3`` semantic, and Stage-1 FoldKV radar bands.

    Uses ``discover_living_bands`` (100% synthetic nonsense entities, zero domain overlap, zero training)
    for sharp Stage-2 ``Q2`` induction + Mirror ``Q3`` disambiguation bands, paired with evenly strided
    folded interior-to-upper ``fold_q2_layers`` for broad Stage-1 ``Q·K + K·K`` Pre-RoPE IR recall.
    """
    t0 = time.perf_counter()
    layers = get_transformer_layers(model)
    L = len(layers)
    skip_set = set(int(x) for x in skip_layers)

    if L < 4:
        f_layers = tuple(i for i in range(L) if i not in skip_set) or (0,)
        q2_fb = tuple(range(max(0, L // 4), max(1, L // 2))) or (0,)
        q3_fb = tuple(range(max(0, L // 2), max(1, L)))
        return FoldRadarBandReport(
            num_layers=L,
            fold_q2_layers=f_layers,
            q2_layers=q2_fb,
            q3_layers=q3_fb,
            fold_q2_hits=tuple(0 for _ in q2_fb),
            fold_q2_scores=tuple(0.0 for _ in q2_fb),
            q3_scores=tuple(0.0 for _ in q3_fb),
            discover_sec=round(time.perf_counter() - t0, 3),
        )

    living_rep: BandDiscoveryReport = discover_living_bands(
        model, tokenizer, k_q2=int(k_q2), k_q3=int(k_q3), head_agg=head_agg
    )
    q2_layers = tuple(living_rep.q2_layers)
    q3_layers = tuple(living_rep.q3_layers) if discover_q3 else tuple(range(L // 2, (3 * L) // 4))
    q3_scores = tuple(living_rep.q3_scores) if discover_q3 else tuple(0.0 for _ in q3_layers)

    # Select evenly strided folded layers spanning [min_folded .. L) (always including discovered Q2 layers!)
    cand = [li for li in range(L) if li not in skip_set]
    if not cand:
        cand = list(range(L))
    target_k = max(2, min(int(k_fold_q2), len(cand)))
    if len(cand) <= target_k:
        radar_set = set(cand)
    else:
        idxs = np.linspace(0, len(cand) - 1, num=target_k)
        radar_set = {cand[int(round(x))] for x in idxs}
    for li in q2_layers:
        if li not in skip_set and 0 <= li < L:
            radar_set.add(li)
    fold_q2 = tuple(sorted(radar_set))

    return FoldRadarBandReport(
        num_layers=L,
        fold_q2_layers=fold_q2,
        q2_layers=q2_layers,
        q3_layers=q3_layers,
        fold_q2_hits=tuple(int(x) for x in living_rep.q2_hits),
        fold_q2_scores=tuple(float(x) for x in living_rep.q2_scores),
        q3_scores=q3_scores,
        discover_sec=round(time.perf_counter() - t0, 3),
    )


# ==============================================================================
# UNIFIED FOLD REASONING ENGINE (B1 TWO-STAGE WAVEFRONT + B2 PR/MIRROR + B3 SNAP)
# ==============================================================================


@dataclass
class FoldReasoningConfig:
    """Configuration for pure-geometry multi-hop reasoning & deliberation over ``FoldKVCache``."""

    max_hops: int = 4
    wave_branch: int = 2
    max_selected_blocks: int = 8
    hop_stop_ratio: float = 0.20
    min_hop_raw_peak: float = 0.08
    min_hop_energy: float = 0.15  # fallback threshold when Stage-2 Q2 lock is disabled
    head_agg: str = "top2"
    sharpness_pad: int = 1
    z_thresh: float = 1.5
    boltzmann_beta: float = 2.5
    center_bath: str = "unit_centered"
    include_window_blocks: bool = True
    # Two-stage radar -> O(1) exact-token Q2 induction lock + attention-focused bridge probing
    use_fold_context_probe: bool = True
    stage1_top_m: int = 20
    use_stage2_q2_lock: bool = True
    focus_probe_left: int = 6
    focus_probe_right: int = 16
    # Phase B2: Uncertainty-driven Mirror-Symmetric Silent Q3 Deliberation
    enable_deliberation: bool = True
    delib_pr_thresh: float = 3.5
    delib_margin_thresh: float = 0.35
    delib_max_candidates: int = 20
    delib_winner_margin: float = 0.28
    delib_multi_keep: int = 3
    delib_bracket_size: int = 4
    delib_tau_fast: float = 0.45
    # Phase B3: Boundary snapping & clean-desk seam halo
    use_coherence_snap: bool = True
    max_snap: int = 12
    probe_seam: int = 6
    seam_halo: int = 10
    always_keep_window_tail: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class WaveStepTelemetry:
    wave: int
    source_block: int  # -1 for Wave 1 (question probe)
    picked_blocks: tuple[int, ...]
    pr: float
    margin: float
    peak: float
    raw_peak: float = 0.0
    halted_leaf: bool = False


@dataclass
class FoldReasoningResult:
    text: str
    generated_ids: list[int]
    eos_hit: bool
    selected_blocks: list[int]
    selected_spans: list[tuple[int, int]]
    hops_executed: int
    wave_telemetry: list[WaveStepTelemetry] = field(default_factory=list)
    deliberation_triggered: bool = False
    deliberation_passes: int = 0
    deliberation_margin: float = 1.0
    deliberation_escalated_bracket: bool = False
    deliberation_candidates: list[int] = field(default_factory=list)
    desk_tokens: int = 0
    doc_tokens: int = 0
    compaction_ratio: float = 1.0
    timings_ms: dict[str, float] = field(default_factory=dict)


def _norm_pos(v: np.ndarray) -> np.ndarray:
    mx = float(v.max()) if len(v) > 0 else 0.0
    return (v / mx) if mx > 1e-12 else np.zeros_like(v, dtype=np.float64)


class FoldReasoningEngine:
    """Pure-geometry Two-Stage reasoning & silent deliberation engine operating directly on ``FoldKVCache``.

    Zero full-doc ``DynamicCache``, zero ``FoldKVCache`` mutation, zero training, zero oracle spans.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        band_report: FoldRadarBandReport | None = None,
        fold_q2_layers: Sequence[int] | None = None,
        q2_layers: Sequence[int] | None = None,
        q3_layers: Sequence[int] | None = None,
        config: FoldReasoningConfig | None = None,
        skip_layers: Sequence[int] = (),
        auto_discover: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config if config is not None else FoldReasoningConfig()
        self.eos_ids = get_eos_ids(model, tokenizer)

        if band_report is not None:
            self.band_report: FoldRadarBandReport | None = band_report
            self.fold_q2_layers = tuple(
                int(x) for x in (fold_q2_layers if fold_q2_layers is not None else band_report.fold_q2_layers)
            )
            self.q2_layers = tuple(
                int(x) for x in (q2_layers if q2_layers is not None else band_report.q2_layers)
            )
            self.q3_layers = tuple(
                int(x) for x in (q3_layers if q3_layers is not None else band_report.q3_layers)
            )
        elif fold_q2_layers is not None and q3_layers is not None:
            self.band_report = None
            self.fold_q2_layers = tuple(int(x) for x in fold_q2_layers)
            self.q2_layers = tuple(int(x) for x in (q2_layers if q2_layers is not None else fold_q2_layers))
            self.q3_layers = tuple(int(x) for x in q3_layers)
        elif auto_discover:
            rep = discover_fold_radar_layers(
                model,
                tokenizer,
                skip_layers=skip_layers,
                head_agg=self.config.head_agg,
                discover_q3=bool(self.config.enable_deliberation),
            )
            self.band_report = rep
            self.fold_q2_layers = rep.fold_q2_layers
            self.q2_layers = rep.q2_layers
            self.q3_layers = rep.q3_layers
        else:
            L = len(get_transformer_layers(model))
            skip_s = set(int(x) for x in skip_layers)
            self.band_report = None
            cand = [li for li in range(L) if li not in skip_s] or list(range(L))
            self.fold_q2_layers = tuple(cand)
            self.q2_layers = tuple(range(max(0, L // 4), max(1, L // 2)))
            self.q3_layers = tuple(range(L // 2, max(L // 2 + 1, (3 * L) // 4)))

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _active_probe_layers(self, cache: FoldKVCache) -> tuple[int, ...]:
        """Filter ``fold_q2_layers`` to folded global layers actually carrying radar slabs."""
        valid = [
            li
            for li in self.fold_q2_layers
            if 0 <= li < len(cache.layers)
            and cache.get_layer(li).is_global
            and (not cache.get_layer(li).is_dense_override)
        ]
        if valid:
            return tuple(valid)
        return tuple(
            li
            for li in range(len(cache.layers))
            if cache.get_layer(li).is_global and (not cache.get_layer(li).is_dense_override)
        )

    def _block_token_span(
        self,
        cache: FoldKVCache,
        block_idx: int,
        doc_len: int,
        *,
        probe_layers: Sequence[int],
        for_probe: bool,
    ) -> tuple[int, int]:
        S = int(cache.fold_config.sink_tokens)
        B_blk = int(cache.fold_config.block_size)
        s0 = max(S, S + int(block_idx) * B_blk)
        e0 = min(int(doc_len), s0 + B_blk)
        if self.config.use_coherence_snap and self.config.max_snap > 0:
            s_sn, e_sn = snap_block_to_coherence_boundaries(
                cache,
                block_idx,
                doc_len,
                probe_layers=probe_layers,
                max_snap=self.config.max_snap,
            )
            if for_probe and self.config.probe_seam > 0:
                s_sn = min(s_sn, max(S, s0 - self.config.probe_seam))
                e_sn = max(e_sn, min(int(doc_len), e0 + self.config.probe_seam))
            return s_sn, e_sn
        if for_probe and self.config.probe_seam > 0:
            return max(S, s0 - self.config.probe_seam), min(int(doc_len), e0 + self.config.probe_seam)
        return s0, e0

    @torch.no_grad()
    def probe_archive(
        self,
        cache: FoldKVCache,
        sink_ids: Sequence[int],
        probe_ids: Sequence[int],
        *,
        probe_layers: Sequence[int],
        excluded: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Run ONE read-only ``Q·K + K·K`` Pre-RoPE IR Boltzmann radar probe against ``cache``.

        Zero mutation to ``cache``. Returns ``(combined_unicity, combined_basin, n_tot)``.
        """
        dev = self.device
        use_ctx = bool(self.config.use_fold_context_probe)
        if use_ctx:
            q_map, k_map = capture_probe_qk_pre(
                self.model,
                list(probe_ids),
                sink_len=0,
                probe_layers=probe_layers,
                device=dev,
                cache=cache,
            )
        else:
            with cache.bypass():
                q_map, k_map = capture_probe_qk_pre(
                    self.model,
                    list(sink_ids) + list(probe_ids),
                    sink_len=len(sink_ids),
                    probe_layers=probe_layers,
                    device=dev,
                    cache=None,
                )

        uq_tot: np.ndarray | None = None
        bq_tot: np.ndarray | None = None
        uk_tot: np.ndarray | None = None
        bk_tot: np.ndarray | None = None
        n_tot = 0
        n_used = 0
        for li in probe_layers:
            if li not in q_map or li not in k_map:
                continue
            q_pre_l, sc_l = q_map[li]
            k_pre_l = k_map[li]
            if int(q_pre_l.shape[0]) != 1:
                raise ValueError(f"FoldReasoningEngine requires batch_size == 1, got {int(q_pre_l.shape[0])}")
            layer = cache.get_layer(li)
            sc_q, _, _ = layer.score_probe_blocks(
                q_pre_l,
                scaling=sc_l,
                include_window=bool(self.config.include_window_blocks),
                center_bath=self.config.center_bath,
            )
            sc_k, _, _ = layer.score_probe_keys(
                k_pre_l,
                include_window=bool(self.config.include_window_blocks),
                center_bath=self.config.center_bath,
            )
            n_l = int(sc_q.shape[-1])
            if n_l == 0 or int(sc_k.shape[-1]) != n_l:
                continue
            uq, bq = fold_probe_layer_energies(
                sc_q[0],
                excluded=excluded,
                head_agg=self.config.head_agg,
                pad=self.config.sharpness_pad,
                z_thresh=self.config.z_thresh,
                boltzmann_beta=self.config.boltzmann_beta,
            )
            uk, bk = fold_probe_layer_energies(
                sc_k[0],
                excluded=excluded,
                head_agg="max",
                pad=self.config.sharpness_pad,
                z_thresh=self.config.z_thresh,
                boltzmann_beta=self.config.boltzmann_beta,
            )
            if uq_tot is None or bq_tot is None or uk_tot is None or bk_tot is None:
                uq_tot = np.zeros(n_l, dtype=np.float64)
                bq_tot = np.zeros(n_l, dtype=np.float64)
                uk_tot = np.zeros(n_l, dtype=np.float64)
                bk_tot = np.zeros(n_l, dtype=np.float64)
                n_tot = n_l
            if len(uq) == n_tot:
                uq_tot += uq
                bq_tot += bq
                uk_tot += uk
                bk_tot += bk
                n_used += 1

        if uq_tot is None or bq_tot is None or uk_tot is None or bk_tot is None or n_used == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, 0

        # Dimensionless fusion of Q·K (asymmetric query attention) and K·K (symmetric entity resonance)
        comb_u = _norm_pos(uk_tot) + _norm_pos(uq_tot) + 0.5 * _norm_pos(bk_tot) + 0.25 * _norm_pos(bq_tot)
        comb_b = _norm_pos(bk_tot) + 0.5 * _norm_pos(bq_tot)
        if excluded:
            for ex in excluded:
                if 0 <= ex < n_tot:
                    comb_u[ex] = 0.0
                    comb_b[ex] = 0.0
        return comb_u, comb_b, n_tot

    @torch.no_grad()
    def _stage2_q2_minidesk(
        self,
        cache: FoldKVCache,
        doc_list: list[int],
        sink_ids: list[int],
        sep_ids: list[int],
        cand_blocks: list[int],
        probe_ids: list[int],
        *,
        probe_layers: Sequence[int],
    ) -> tuple[list[int], np.ndarray, float, float, float, dict[int, int]]:
        """Stage-2 ``O(1)`` exact-token ``Q2`` induction lock on ``<= M`` candidate blocks (zero cache mutation).

        Runs inside ``cache.bypass()`` + ``attach_living_reasoning(model)`` on a compact ``~600``-token
        mini-desk regardless of document length ``4K -> 262K``. Also extracts the exact document token
        index ``peak_doc_pos_by_blk[bi]`` receiving peak ``Q2`` induction attention inside each candidate
        block (zero extra matmuls) so Wave 2+ probes focus tightly on the matched bridge clause rather
        than surrounding filler prose.
        Returns ``(ordered_cands, norm_energies_in_cand_order, pr, margin, raw_peak_mean, peak_doc_pos_by_blk)``.
        """
        cands = sorted(set(int(b) for b in cand_blocks))
        if len(cands) <= 1 or not self.q2_layers:
            return cands, np.ones(len(cands), dtype=np.float64), 1.0, 1.0, 1.0, {}

        L_doc = len(doc_list)
        S_cfg = len(sink_ids)
        halo = max(0, int(self.config.seam_halo))
        sub_ids: list[int] = list(sink_ids)
        sub_spans: list[tuple[int, int]] = []
        doc_offsets: list[int] = []
        valid_cands: list[int] = []
        for bi in cands:
            s_b, e_b = self._block_token_span(cache, bi, L_doc, probe_layers=probe_layers, for_probe=False)
            lo = max(S_cfg, s_b - halo)
            hi = min(L_doc, e_b + halo)
            if hi <= lo:
                continue
            if valid_cands and sep_ids:
                sub_ids.extend(sep_ids)
            ns = len(sub_ids)
            sub_ids.extend(doc_list[lo:hi])
            sub_spans.append((ns, len(sub_ids)))
            doc_offsets.append(lo)
            valid_cands.append(bi)

        nb = len(valid_cands)
        if nb <= 1:
            return valid_cands, np.ones(nb, dtype=np.float64), 1.0, 1.0, 1.0, {}

        pre_cut = len(sub_ids)
        sub_ids.extend(probe_ids)

        dev = self.device
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
        for bi_loc, (s, e) in enumerate(sub_spans):
            t2b[0, s:e] = bi_loc + 1

        norm_e = np.zeros(nb, dtype=np.float64)
        tok_acc = np.zeros(pre_cut, dtype=np.float64)
        raw_peaks: list[float] = []
        with cache.bypass():
            with attach_living_reasoning(self.model):
                st = LIVING_SDPA_STATE
                reset_living_sdpa_state()
                st.active = True
                st.kv_pre_len = pre_cut
                st.num_blocks = nb
                st.tok_to_block = t2b
                st.radar_q_offset = pre_cut
                st.radar_layers = set(self.q2_layers)
                st.bias_tensor = None
                st.mask_radar_with_bias = False
                st.capture_tok_peak = True
                try:
                    self.model(input_ids=torch.tensor([sub_ids], dtype=torch.long, device=dev), use_cache=False)
                    for li in self.q2_layers:
                        if li in st.radar_obs:
                            obs = st.radar_obs[li][0].cpu().numpy()
                            el = layer_sinkfree_energy(obs, head_agg=self.config.head_agg, pad=0)
                            mx = float(el.max())
                            raw_peaks.append(mx)
                            if mx > 1e-9:
                                norm_e += el / mx
                        if li in st.tok_radar_obs:
                            tp = st.tok_radar_obs[li][0].cpu().numpy().astype(np.float64, copy=False)
                            if len(tp) == pre_cut:
                                tmx = float(tp.max())
                                if tmx > 1e-9:
                                    tok_acc += tp / tmx
                finally:
                    reset_living_sdpa_state()

        peak_doc_pos_by_blk: dict[int, int] = {}
        for bi_loc, bi_glob in enumerate(valid_cands):
            s_l, e_l = sub_spans[bi_loc]
            if e_l > s_l:
                rel_p = int(np.argmax(tok_acc[s_l:e_l]))
                peak_doc_pos_by_blk[bi_glob] = doc_offsets[bi_loc] + rel_p

        raw_peak_mean = float(np.mean(raw_peaks)) if raw_peaks else 0.0
        # Compute PR on squared coherence amplitude so tiny background tails never mask a sharp Q2 lock!
        pr, margin, _ = compute_energy_uncertainty(norm_e * norm_e, top_m=nb, pad=0)
        _, margin_lin, _ = compute_energy_uncertainty(norm_e, top_m=nb, pad=0)
        return valid_cands, norm_e, pr, margin_lin, raw_peak_mean, peak_doc_pos_by_blk

    @torch.no_grad()
    def _greedy_generate_clean_desk(
        self,
        desk_ids: list[int],
        *,
        max_new_tokens: int,
    ) -> tuple[str, list[int], bool]:
        dev = self.device
        inp = torch.tensor([desk_ids], dtype=torch.long, device=dev)
        out = self.model(input_ids=inp, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt[0, 0].item())]
        eos_hit = gen[0] in self.eos_ids
        for _ in range(max(0, int(max_new_tokens) - 1)):
            if eos_hit:
                break
            og = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = og.past_key_values
            nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item())
            gen.append(tid)
            if tid in self.eos_ids:
                eos_hit = True
        pre_eos: list[int] = []
        for t in gen:
            if t in self.eos_ids:
                break
            pre_eos.append(t)
        text = self.tokenizer.decode(pre_eos, skip_special_tokens=True) if hasattr(self.tokenizer, "decode") else ""
        return text, gen, eos_hit

    @staticmethod
    def _overlaps_covered(
        block_idx: int,
        S_cfg: int,
        B_blk: int,
        L_doc: int,
        covered_intervals: list[tuple[int, int]],
    ) -> bool:
        lo = S_cfg + block_idx * B_blk
        hi = min(L_doc, lo + B_blk)
        blen = max(1, hi - lo)
        for c_lo, c_hi in covered_intervals:
            ov = min(hi, c_hi) - max(lo, c_lo)
            if ov * 4 >= blen:  # >= 25% of block already covered on desk
                return True
        return False

    @torch.no_grad()
    def answer(
        self,
        cache: FoldKVCache,
        doc_ids: Sequence[int],
        question_ids: Sequence[int],
        *,
        max_new_tokens: int = 32,
        enable_wavefront: bool = True,
        enable_deliberation: bool | None = None,
    ) -> FoldReasoningResult:
        """Answer ``question_ids`` over an already-prefilled ``FoldKVCache`` with ZERO cache mutation."""
        t0 = time.perf_counter()
        doc_list = [int(x) for x in doc_ids]
        q_list = [int(x) for x in question_ids]
        L_doc = len(doc_list)
        S_cfg = min(int(cache.fold_config.sink_tokens), L_doc)
        B_blk = int(cache.fold_config.block_size)
        sink_ids = doc_list[:S_cfg]
        probe_layers = self._active_probe_layers(cache)
        use_delib = self.config.enable_deliberation if enable_deliberation is None else bool(enable_deliberation)
        use_s2 = bool(self.config.use_stage2_q2_lock) and len(self.q2_layers) > 0

        # Validate batch_size == 1 cleanly
        for li in probe_layers:
            ly = cache.get_layer(li)
            if ly.k_sink is not None and int(ly.k_sink.shape[0]) != 1:
                raise ValueError(f"FoldReasoningEngine requires batch_size == 1, got {int(ly.k_sink.shape[0])}")

        selected: list[int] = []
        visited: set[int] = set()
        covered_intervals: list[tuple[int, int]] = []
        delib_rejected: set[int] = set()
        telemetry: list[WaveStepTelemetry] = []
        delib_triggered = False
        delib_passes = 0
        delib_margin = 1.0
        delib_bracket = False
        delib_cands: list[int] = []

        sep_ids: list[int] = []
        if hasattr(self.tokenizer, "encode"):
            try:
                enc_sep = self.tokenizer.encode("\n", add_special_tokens=False)
                if enc_sep:
                    sep_ids = [int(enc_sep[0])]
            except Exception:
                sep_ids = []

        def _record_selected(bi: int) -> None:
            if bi not in visited:
                selected.append(bi)
                visited.add(bi)
                s_b, e_b = self._block_token_span(cache, bi, L_doc, probe_layers=probe_layers, for_probe=False)
                halo = max(0, int(self.config.seam_halo))
                covered_intervals.append((max(S_cfg, s_b - halo), min(L_doc, e_b + halo)))

        # --- WAVE 1: Stage-1 O(N_b) FoldKV Radar Probe -> Stage-2 O(1) Q2 Lock / B2 Mirror Delib ---
        t_w0 = time.perf_counter()
        u1, b1, n_tot = self.probe_archive(cache, sink_ids, q_list, probe_layers=probe_layers)
        if n_tot == 0:
            with cache.bypass():
                desk_ids = doc_list + q_list
                text, gen, eos_hit = self._greedy_generate_clean_desk(desk_ids, max_new_tokens=max_new_tokens)
            return FoldReasoningResult(
                text=text,
                generated_ids=gen,
                eos_hit=eos_hit,
                selected_blocks=[],
                selected_spans=[],
                hops_executed=0,
                desk_tokens=len(desk_ids),
                doc_tokens=L_doc,
                compaction_ratio=1.0,
                timings_ms={"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
            )

        # Build Stage-1 top-M candidate pool (combining unicity + multi-basin peaks)
        top_m = min(int(self.config.stage1_top_m), n_tot)
        ord_u1 = np.argsort(-u1, kind="mergesort").tolist()
        ord_b1 = np.argsort(-b1, kind="mergesort").tolist()
        s1_cands_ordered: list[int] = []
        half_m = max(1, (top_m + 1) // 2)
        for bi in ord_u1[:half_m] + ord_b1[:top_m]:
            if int(bi) not in s1_cands_ordered:
                s1_cands_ordered.append(int(bi))
            if len(s1_cands_ordered) >= top_m:
                break

        peak_pos_by_blk: dict[int, int] = {}
        if use_s2 and len(s1_cands_ordered) >= 2:
            cands_w1, e2_w1, pr1, m_coh1, raw_peak1, peak_pos_by_blk = self._stage2_q2_minidesk(
                cache, doc_list, sink_ids, sep_ids, s1_cands_ordered, q_list, probe_layers=probe_layers
            )
            peak1 = float(e2_w1.max()) if len(e2_w1) else 0.0
            ord_w1 = [cands_w1[i] for i in np.argsort(-e2_w1, kind="mergesort").tolist()]
        else:
            cands_w1 = s1_cands_ordered
            pr1, m_coh1, peak1 = compute_energy_uncertainty(u1, top_m=32, pad=self.config.sharpness_pad)
            raw_peak1 = peak1
            ord_w1 = [int(x) for x in ord_u1[:top_m]]

        # Sharp single-basin lock: crisp Q2 winner (m_coh1 >= threshold) skips Q3 silent deliberation!
        sharp_single_lock = (
            raw_peak1 >= (float(self.config.min_hop_raw_peak) if use_s2 else float(self.config.min_hop_energy))
            and (
                (use_s2 and m_coh1 >= float(self.config.delib_margin_thresh))
                or (
                    m_coh1 >= float(self.config.delib_margin_thresh)
                    and pr1 <= float(self.config.delib_pr_thresh)
                )
            )
        )

        frontier: list[int] = []
        t_delib_start = time.perf_counter()
        if use_delib and (not sharp_single_lock) and n_tot > 2 and len(self.q3_layers) > 0:
            # Phase B2: Escalate top multi-basin competing blocks into Mirror-Symmetric Silent Q3 Deliberation!
            c_k = min(int(self.config.delib_max_candidates), n_tot)
            # Prioritize basin-broad candidates (catches 10+/12 identical-entity negation distractors)
            # while guaranteeing the top Stage-2 Q2 picks are always included.
            delib_seed: list[int] = []
            for bi in ord_w1[:4] + ord_b1[:c_k] + ord_u1[:c_k]:
                if int(bi) not in delib_seed:
                    delib_seed.append(int(bi))
                if len(delib_seed) >= c_k:
                    break
            raw_cands = sorted(delib_seed)
            halo_d = max(0, int(self.config.seam_halo))
            sub_ids: list[int] = list(sink_ids)
            sub_spans: list[tuple[int, int]] = []
            valid_cands: list[int] = []
            for bi in raw_cands:
                s_b, e_b = self._block_token_span(cache, bi, L_doc, probe_layers=probe_layers, for_probe=False)
                lo = max(S_cfg, s_b - halo_d)
                hi = min(L_doc, e_b + halo_d)
                if hi <= lo:
                    continue
                if valid_cands and sep_ids:
                    sub_ids.extend(sep_ids)
                ns = len(sub_ids)
                sub_ids.extend(doc_list[lo:hi])
                sub_spans.append((ns, len(sub_ids)))
                valid_cands.append(bi)

            delib_cands = valid_cands
            if len(delib_cands) >= 2:
                sub_pre_cut = len(sub_ids)
                sub_ids.extend(q_list)
                with cache.bypass():
                    d_res: MirrorDeliberationResult = deliberate_mirror_clean_desk(
                        self.model,
                        sub_ids,
                        sub_spans,
                        doc_start=S_cfg,
                        pre_cut=sub_pre_cut,
                        q3_layers=self.q3_layers,
                        bracket_size=self.config.delib_bracket_size,
                        tau_fast=self.config.delib_tau_fast,
                    )
                delib_triggered = True
                delib_passes = int(d_res.silent_passes)
                delib_margin = float(d_res.final_margin)
                delib_bracket = bool(d_res.escalated_to_bracket)

                ranked_global = [delib_cands[idx] for idx in d_res.ranked_final if 0 <= idx < len(delib_cands)]
                if not ranked_global and 0 <= d_res.winner < len(delib_cands):
                    ranked_global = [delib_cands[d_res.winner]]

                if d_res.final_margin >= float(self.config.delib_winner_margin):
                    picks = ranked_global[:1]
                    delib_rejected = set(delib_cands) - set(picks)
                else:
                    picks = ranked_global[: max(1, int(self.config.delib_multi_keep))]

                for p_b in picks:
                    _record_selected(p_b)
                frontier = list(picks[: max(1, min(2, len(picks)))])
                telemetry.append(
                    WaveStepTelemetry(
                        wave=1,
                        source_block=-1,
                        picked_blocks=tuple(picks),
                        pr=round(pr1, 4),
                        margin=round(m_coh1, 4),
                        peak=round(peak1, 4),
                        raw_peak=round(raw_peak1, 5),
                        halted_leaf=False,
                    )
                )
        t_delib_end = time.perf_counter()

        if not selected:
            k1 = 1 if (m_coh1 >= float(self.config.delib_margin_thresh) or use_delib) else min(int(self.config.wave_branch), len(ord_w1))
            picks = ord_w1[: max(1, k1)]
            for p_b in picks:
                _record_selected(p_b)
            frontier = list(picks)
            telemetry.append(
                WaveStepTelemetry(
                    wave=1,
                    source_block=-1,
                    picked_blocks=tuple(picks),
                    pr=round(pr1, 4),
                    margin=round(m_coh1, 4),
                    peak=round(peak1, 4),
                    raw_peak=round(raw_peak1, 5),
                    halted_leaf=False,
                )
            )

        hops_executed = 1

        # --- WAVES 2 .. max_hops: Two-Stage Adaptive Multi-Hop Wavefront Relay ---
        if enable_wavefront and int(self.config.max_hops) > 1:
            for wave_idx in range(2, int(self.config.max_hops) + 1):
                if (
                    not frontier
                    or len(selected) >= int(self.config.max_selected_blocks)
                    or (len(visited) + len(delib_rejected)) >= n_tot
                ):
                    break
                next_frontier: list[int] = []
                for src in frontier:
                    if len(selected) >= int(self.config.max_selected_blocks):
                        break
                    if src in peak_pos_by_blk and (self.config.focus_probe_left > 0 or self.config.focus_probe_right > 0):
                        # Pure-geometry Q2 attention-focused bridge clause window (eliminates surrounding filler prose!)
                        pk_p = int(peak_pos_by_blk[src])
                        s_p = max(S_cfg, pk_p - int(self.config.focus_probe_left))
                        e_p = min(L_doc, pk_p + int(self.config.focus_probe_right))
                    else:
                        s_p, e_p = self._block_token_span(
                            cache, src, L_doc, probe_layers=probe_layers, for_probe=True
                        )
                    if e_p <= s_p:
                        continue
                    raw_s = S_cfg + src * B_blk
                    raw_e = min(L_doc, raw_s + B_blk)
                    local_ex = set(visited) | delib_rejected
                    if s_p < raw_s and src - 1 >= 0:
                        local_ex.add(src - 1)
                    if e_p > raw_e and src + 1 < n_tot:
                        local_ex.add(src + 1)
                    # Exclude any block already substantially covered by previously selected spans (prevents backward bounce!)
                    for bi_chk in range(n_tot):
                        if bi_chk not in local_ex and self._overlaps_covered(bi_chk, S_cfg, B_blk, L_doc, covered_intervals):
                            local_ex.add(bi_chk)

                    if len(local_ex) >= n_tot:
                        continue

                    probe_toks = doc_list[s_p:e_p]
                    uh, bh, _ = self.probe_archive(
                        cache, sink_ids, probe_toks, probe_layers=probe_layers, excluded=local_ex
                    )
                    ord_uh = [int(i) for i in np.argsort(-uh, kind="mergesort").tolist() if int(i) not in local_ex and uh[int(i)] > 0.0]
                    if not ord_uh:
                        telemetry.append(
                            WaveStepTelemetry(
                                wave=wave_idx, source_block=src, picked_blocks=(), pr=1.0, margin=0.0, peak=0.0, raw_peak=0.0, halted_leaf=True
                            )
                        )
                        continue

                    top_m_h = min(int(self.config.stage1_top_m), len(ord_uh))
                    cands_h_in = ord_uh[:top_m_h]
                    if use_s2 and len(cands_h_in) >= 2:
                        cands_h, e2_h, pr_h, m_h, raw_peak_h, pk_h_map = self._stage2_q2_minidesk(
                            cache, doc_list, sink_ids, sep_ids, cands_h_in, probe_toks, probe_layers=probe_layers
                        )
                        peak_pos_by_blk.update(pk_h_map)
                        peak_h = float(e2_h.max()) if len(e2_h) else 0.0
                        ord_h = [cands_h[i] for i in np.argsort(-e2_h, kind="mergesort").tolist()]
                        stop_floor = max(
                            float(self.config.min_hop_raw_peak),
                            float(self.config.hop_stop_ratio) * raw_peak1,
                        )
                        halt_val = raw_peak_h
                    else:
                        pr_h, m_h, peak_h = compute_energy_uncertainty(uh, top_m=32, pad=self.config.sharpness_pad)
                        raw_peak_h = peak_h
                        ord_h = cands_h_in
                        stop_floor = max(
                            float(self.config.min_hop_energy),
                            float(self.config.hop_stop_ratio) * raw_peak1,
                        )
                        halt_val = peak_h

                    if halt_val < stop_floor:
                        telemetry.append(
                            WaveStepTelemetry(
                                wave=wave_idx,
                                source_block=src,
                                picked_blocks=(),
                                pr=round(pr_h, 4),
                                margin=round(m_h, 4),
                                peak=round(peak_h, 4),
                                raw_peak=round(raw_peak_h, 5),
                                halted_leaf=True,
                            )
                        )
                        continue

                    # Adaptive branching: 1 crisp pick when margin is sharp, 2 when unsettled on intermediate hops
                    k_pick = (
                        min(int(self.config.wave_branch), 2)
                        if (wave_idx <= 3 and (m_h < 0.35 or pr_h > 2.2))
                        else 1
                    )
                    picked_h: list[int] = []
                    for c_blk in ord_h[:k_pick]:
                        if c_blk not in visited and len(selected) < int(self.config.max_selected_blocks):
                            _record_selected(c_blk)
                            picked_h.append(c_blk)
                            next_frontier.append(c_blk)
                    telemetry.append(
                        WaveStepTelemetry(
                            wave=wave_idx,
                            source_block=src,
                            picked_blocks=tuple(picked_h),
                            pr=round(pr_h, 4),
                            margin=round(m_h, 4),
                            peak=round(peak_h, 4),
                            raw_peak=round(raw_peak_h, 5),
                            halted_leaf=(len(picked_h) == 0),
                        )
                    )
                if not next_frontier:
                    break
                hops_executed = wave_idx
                # Cap frontier width to 2 highest-priority blocks per wave for bounded O(1) runtime
                frontier = next_frontier[:2]

        t_wf_end = time.perf_counter()

        # --- CLEAN-DESK ASSEMBLY & EXACT GENERATION (Chronological, Seam-Halo Protected) ---
        raw_intervals: list[tuple[int, int]] = []
        halo = max(0, int(self.config.seam_halo))
        for bi in sorted(set(selected)):
            s_b, e_b = self._block_token_span(
                cache, bi, L_doc, probe_layers=probe_layers, for_probe=False
            )
            lo = max(S_cfg, s_b - halo)
            hi = min(L_doc, e_b + halo)
            if hi > lo:
                raw_intervals.append((lo, hi))
        tail_keep = max(0, int(self.config.always_keep_window_tail))
        if tail_keep > 0 and L_doc > S_cfg:
            raw_intervals.append((max(S_cfg, L_doc - tail_keep), L_doc))

        merged_intervals: list[tuple[int, int]] = []
        for lo, hi in sorted(raw_intervals):
            if merged_intervals and lo <= merged_intervals[-1][1]:
                merged_intervals[-1] = (merged_intervals[-1][0], max(merged_intervals[-1][1], hi))
            else:
                merged_intervals.append((lo, hi))

        selected_spans = merged_intervals
        desk_doc_ids: list[int] = list(sink_ids)
        for idx_iv, (lo, hi) in enumerate(merged_intervals):
            if idx_iv > 0 and sep_ids:
                desk_doc_ids.extend(sep_ids)
            desk_doc_ids.extend(doc_list[lo:hi])
        desk_ids = desk_doc_ids + q_list

        t_gen0 = time.perf_counter()
        with cache.bypass():
            text, gen, eos_hit = self._greedy_generate_clean_desk(desk_ids, max_new_tokens=max_new_tokens)
        t_end = time.perf_counter()

        desk_doc_len = len(desk_doc_ids)
        return FoldReasoningResult(
            text=text,
            generated_ids=gen,
            eos_hit=eos_hit,
            selected_blocks=sorted(set(selected)),
            selected_spans=selected_spans,
            hops_executed=hops_executed,
            wave_telemetry=telemetry,
            deliberation_triggered=delib_triggered,
            deliberation_passes=delib_passes,
            deliberation_margin=round(delib_margin, 4),
            deliberation_escalated_bracket=delib_bracket,
            deliberation_candidates=delib_cands,
            desk_tokens=len(desk_ids),
            doc_tokens=L_doc,
            compaction_ratio=round(float(L_doc) / max(1.0, float(desk_doc_len)), 2),
            timings_ms={
                "delib_ms": round((t_delib_end - t_delib_start) * 1000.0, 2),
                "wavefront_total_ms": round((t_wf_end - t_w0) * 1000.0, 2),
                "clean_desk_gen_ms": round((t_end - t_gen0) * 1000.0, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
            },
        )
