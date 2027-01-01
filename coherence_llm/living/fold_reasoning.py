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
import torch.nn.functional as F

from coherence_llm.living.anatomy_bands import (
    BandDiscoveryReport,
    discover_living_bands,
)
from coherence_llm.living.controller import get_eos_ids
from coherence_llm.living.deliberation import (
    MirrorDeliberationResult,
    deliberate_mirror_clean_desk,
)
from coherence_llm.living.kernels import (
    CLR_K_MAX,
    CLR_R,
    clr_step,
    layer_sinkfree_energy,
)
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
def _snap_blocks_batch(
    cache: FoldKVCache,
    block_specs: Sequence[tuple[int, int | None]],
    doc_len: int,
    *,
    probe_layers: Sequence[int],
    max_snap: int = 16,
    win: int = 4,
    snap_z_thresh: float = 1.45,
    snap_min_drop: float = 0.04,
    excluded_blocks: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Batch significance-gated, causal-boundary-guided snapping across multiple blocks in ONE unpack pass.

    Strictly honors ``excluded_blocks`` (``Astra R1 P1-7``): excluded blocks are never unpacked or
    read as left/right snapping neighbors via ``unpack_blocks_pre_ir_map``.
    """
    if not block_specs:
        return []
    ex_set = {int(b) for b in excluded_blocks} if excluded_blocks else set()
    S = int(cache.fold_config.sink_tokens)
    B_blk = int(cache.fold_config.block_size)
    L_doc = int(doc_len)
    results: list[tuple[int, int]] = []
    if max_snap <= 0:
        for bi, _ in block_specs:
            s0 = max(S, S + int(bi) * B_blk)
            e0 = min(L_doc, s0 + B_blk)
            results.append((s0, max(s0, e0)))
        return results

    n_b_max = 0
    for li in probe_layers:
        layer = cache.get_layer(int(li))
        if not layer.is_dense_override and layer.is_global:
            w_len = 0 if layer.k_window_pre is None else int(layer.k_window_pre.shape[2])
            n_tot_l = layer.num_archived_blocks + ((w_len + B_blk - 1) // B_blk if w_len > 0 else 0)
            n_b_max = max(n_b_max, n_tot_l)

    active_items: list[tuple[int, int, int, int, bool, bool, bool, bool, list[int]]] = []
    needed_blks: set[int] = set()
    for idx_sp, (bi_raw, peak_doc_pos) in enumerate(block_specs):
        bi = int(bi_raw)
        s_raw = S + bi * B_blk
        e_raw = min(L_doc, s_raw + B_blk)
        results.append((max(S, s_raw), max(S, e_raw)))
        if n_b_max == 0 or s_raw >= e_raw or (bi in ex_set):
            continue
        has_left = bi > 0 and ((bi - 1) not in ex_set)
        has_right = (bi + 1) < n_b_max and e_raw < L_doc and ((bi + 1) not in ex_set)
        near_left_pk = False
        near_right_pk = False
        if peak_doc_pos is not None:
            pk = int(peak_doc_pos)
            prox = max(12, (5 * B_blk) // 8)
            if pk - s_raw > prox:
                has_left = False
            if e_raw - pk > prox:
                has_right = False
            near_left_pk = has_left and ((pk - s_raw) <= 12)
            near_right_pk = has_right and ((e_raw - pk) <= 12)
        if not has_left and not has_right:
            continue
        blk_list: list[int] = []
        if has_left:
            blk_list.append(bi - 1)
        blk_list.append(bi)
        if has_right:
            blk_list.append(bi + 1)
        needed_blks.update(blk_list)
        active_items.append((idx_sp, bi, s_raw, e_raw, has_left, has_right, near_left_pk, near_right_pk, blk_list))

    if not active_items or not needed_blks:
        return results

    w = max(2, int(win))
    snap_layers = list(probe_layers)
    if len(snap_layers) > 6:
        step = max(1, len(snap_layers) // 6)
        snap_layers = snap_layers[::step][:6]
    mid_idx = len(snap_layers) // 2

    # Unpack ALL unique blocks needed across the entire batch in ONE K-only call per layer!
    needed_sorted = sorted(needed_blks)
    layer_maps: list[dict[int, torch.Tensor]] = []
    for li in snap_layers:
        layer = cache.get_layer(int(li))
        dev_l = layer.ir_mask.device
        layer_maps.append(layer.unpack_blocks_pre_ir_map(needed_sorted, device=dev_l))

    min_drop = max(0.0, float(snap_min_drop))
    for idx_sp, _bi, s_raw, e_raw, has_left, has_right, near_left_pk, near_right_pk, blk_list in active_items:
        base_offset = S + blk_list[0] * B_blk
        cos_profiles: list[torch.Tensor] = []
        rep_k_span: torch.Tensor | None = None
        for idx_l, bmap in enumerate(layer_maps):
            parts = [bmap[b] for b in blk_list if b in bmap]
            if not parts:
                continue
            k_span = torch.cat(parts, dim=0)
            T_s = int(k_span.shape[0])
            if T_s < 2 * w + 1:
                continue
            dev_l = k_span.device
            csum = torch.zeros((T_s + 1, int(k_span.shape[1])), device=dev_l, dtype=torch.float32)
            torch.cumsum(k_span.float(), dim=0, out=csum[1:])
            vl = csum[w : T_s - w + 1] - csum[0 : T_s - 2 * w + 1]
            vr = csum[2 * w : T_s + 1] - csum[w : T_s - w + 1]
            nl = vl.norm(dim=-1)
            nr = vr.norm(dim=-1)
            valid_c = (nl > 1e-9) & (nr > 1e-9)
            dots = (vl * vr).sum(dim=-1)
            cos_mid = torch.where(valid_c, dots / (nl * nr).clamp_min(1e-18), torch.ones_like(dots))
            prof = torch.ones(T_s, device=dev_l, dtype=torch.float32)
            prof[w : T_s - w + 1] = cos_mid
            cos_profiles.append(prof.detach().cpu())
            if idx_l == mid_idx or rep_k_span is None:
                rep_k_span = k_span.detach()

        if not cos_profiles:
            continue
        min_len = min(int(p.shape[0]) for p in cos_profiles)
        mean_prof = torch.stack([p[:min_len] for p in cos_profiles], dim=0).mean(dim=0).numpy().astype(np.float64)
        interior = mean_prof[w : min_len - w + 1]
        if interior.size < 3:
            continue

        prof_med = float(np.median(interior))
        prof_mad = 1.4826 * float(np.median(np.abs(interior - prof_med)))
        prof_std = float(np.std(interior))
        prof_scale = prof_mad if prof_mad > 1e-5 else max(prof_std, 1e-5)
        trough_ceil = prof_med - float(snap_z_thresh) * prof_scale
        deep_pk_ceil = prof_med - max(2.0, float(snap_z_thresh)) * prof_scale

        local_s = s_raw - base_offset
        local_e = min(min_len, e_raw - base_offset)
        cut_val_l = float(mean_prof[min(local_s, min_len - 1)]) if has_left else float("-inf")
        cut_val_r = float(mean_prof[min(local_e, min_len - 1)]) if has_right else float("-inf")
        # Snap outward whenever the fixed block cut is NOT already at a deep trough, OR when a hot Q2
        # peak sits right next to the seam (internal entity->predicate dip may precede true clause end).
        need_left = has_left and (cut_val_l > trough_ceil or near_left_pk)
        need_right = has_right and (cut_val_r > trough_ceil or near_right_pk)
        if not need_left and not need_right:
            continue

        # Run strictly-causal compute_coherence_boundaries ONLY when at least one edge needs checking
        causal_cuts: set[int] = set()
        if rep_k_span is not None and int(rep_k_span.shape[0]) >= 2 * w + 1:
            c_spans = compute_coherence_boundaries(
                rep_k_span[:min_len],
                b_min=max(8, B_blk // 2),
                b_max=B_blk + int(max_snap),
                win=w,
                z_thresh=max(0.6, float(snap_z_thresh)),
            )
            causal_cuts = {int(e) for _, e in c_spans[:-1] if w <= int(e) <= (min_len - w)}

        def _pick_significant_trough(lo: int, hi: int, cut_val: float, allow_deep_pk: bool, from_left: bool) -> int | None:
            if lo > hi:
                return None
            # Pure-geometry UNIVERSAL NEAREST-FIRST phase-shift boundary: evaluate BOTH qualifying
            # causal cuts and the outward local-minimum walk, and pick whichever is strictly nearest
            # to the block cut (never letting a farther causal cut jump past a nearer local minimum).
            cut_edge = (hi + 1) if from_left else (lo - 1)
            outward_indices = range(hi, lo - 1, -1) if from_left else range(lo, hi + 1)
            cand_causal: int | None = None
            for c in outward_indices:
                if c in causal_cuts:
                    cv = float(mean_prof[c])
                    ok_std = (cv <= trough_ceil) and ((cut_val - cv) >= min_drop)
                    ok_pk = allow_deep_pk and (cv <= deep_pk_ceil)
                    if ok_std or ok_pk:
                        cand_causal = int(c)
                        break

            # Walk outward to the first crossing below trough_ceil with >= min_drop, then descend to its local minimum
            cand_walk: int | None = None
            step = -1 if from_left else 1
            cur = hi if from_left else lo
            limit = lo if from_left else hi
            while (cur >= limit) if from_left else (cur <= limit):
                cv = float(mean_prof[cur])
                if cv <= trough_ceil and (cut_val - cv) >= min_drop:
                    best_t = cur
                    best_v = cv
                    nxt = cur + step
                    while ((nxt >= limit) if from_left else (nxt <= limit)) and float(mean_prof[nxt]) < best_v:
                        best_t = nxt
                        best_v = float(mean_prof[nxt])
                        nxt += step
                    cand_walk = int(best_t)
                    break
                cur += step

            if cand_walk is None and allow_deep_pk and (hi - lo) >= 3:
                # Skip immediate 2-token shoulder of an internal seam dip when completing a peak-adjacent clause
                lo2, hi2 = (lo, hi - 2) if from_left else (lo + 2, hi)
                if lo2 <= hi2:
                    cur2 = hi2 if from_left else lo2
                    lim2 = lo2 if from_left else hi2
                    while (cur2 >= lim2) if from_left else (cur2 <= lim2):
                        cv2 = float(mean_prof[cur2])
                        if cv2 <= deep_pk_ceil:
                            best_t = cur2
                            best_v = cv2
                            nxt = cur2 + step
                            while ((nxt >= lim2) if from_left else (nxt <= lim2)) and float(mean_prof[nxt]) < best_v:
                                best_t = nxt
                                best_v = float(mean_prof[nxt])
                                nxt += step
                            cand_walk = int(best_t)
                            break
                        cur2 += step

            if cand_causal is not None and cand_walk is not None:
                return cand_causal if abs(cand_causal - cut_edge) <= abs(cand_walk - cut_edge) else cand_walk
            return cand_causal if cand_causal is not None else cand_walk

        s_out, e_out = s_raw, e_raw
        if need_left:
            lo_l = max(w, local_s - int(max_snap))
            hi_l = min(min_len - w, local_s - 1)
            snapped_l = _pick_significant_trough(lo_l, hi_l, cut_val_l, near_left_pk, True)
            if snapped_l is not None:
                s_out = max(S, base_offset + snapped_l)
        if need_right:
            lo_r = max(w, local_e + 1)
            hi_r = min(min_len - w, local_e + int(max_snap))
            snapped_r = _pick_significant_trough(lo_r, hi_r, cut_val_r, near_right_pk, False)
            if snapped_r is not None:
                e_out = min(L_doc, base_offset + snapped_r)
        results[idx_sp] = (s_out, e_out)

    return results


@torch.no_grad()
def snap_block_to_coherence_boundaries(
    cache: FoldKVCache,
    block_idx: int,
    doc_len: int,
    *,
    probe_layers: Sequence[int],
    max_snap: int = 16,
    win: int = 4,
    snap_z_thresh: float = 1.45,
    snap_min_drop: float = 0.04,
    peak_doc_pos: int | None = None,
    excluded_blocks: set[int] | None = None,
) -> tuple[int, int]:
    """Significance-gated, causal-boundary-guided snapping of fixed block ``block_idx`` to IR phase shifts."""
    return _snap_blocks_batch(
        cache,
        [(int(block_idx), peak_doc_pos)],
        doc_len,
        probe_layers=probe_layers,
        max_snap=max_snap,
        win=win,
        snap_z_thresh=snap_z_thresh,
        snap_min_drop=snap_min_drop,
        excluded_blocks=excluded_blocks,
    )[0]


# ==============================================================================
# PHASE B1 + B2: VECTORIZED GPU/TORCH BOLTZMANN SINK-FREE RADAR ENERGY & PR
# ==============================================================================


@torch.no_grad()
def _fold_probe_layer_energies_torch(
    scores_l: torch.Tensor | np.ndarray,
    *,
    excluded: set[int] | None = None,
    head_agg: str = "top2",
    pad: int = 1,
    z_thresh: float = 1.5,
    boltzmann_beta: float = 2.5,
    block_ids: Sequence[int] | torch.Tensor | None = None,
    bath_trim_top_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized device-native (CUDA/MPS/CPU) Boltzmann sink-free ``(unicity_e, basin_e)`` kernel.

    Zero Python per-token loops and zero GPU->CPU copies of ``[H, L_p, N_tot]``; matches the FP64
    exact median/MAD + linear-interpolated ``q75`` definition within float32 roundoff (typical
    ``< 1e-5``, stress relative ``<= 5e-4``). Supports arbitrary sparse candidate subsets via
    ``block_ids`` so ``pad`` uses true document block-ID distance during Stage-1.5 refinement.
    """
    if isinstance(scores_l, torch.Tensor):
        t = scores_l.detach().to(dtype=torch.float32)
    else:
        t = torch.as_tensor(scores_l, dtype=torch.float32)
    if t.ndim != 3:
        raise ValueError(f"Expected scores_l shape [H, L_p, N_tot], got {tuple(t.shape)}")
    dev = t.device
    t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    H, Lp, nb = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    if nb == 0 or Lp == 0 or H == 0:
        z0 = torch.zeros(nb, device=dev, dtype=torch.float32)
        return z0, z0.clone()

    if excluded:
        avail_np = np.ones(nb, dtype=bool)
        for ex in excluded:
            if 0 <= ex < nb:
                avail_np[ex] = False
        avail_t = torch.from_numpy(avail_np).to(device=dev)
        n_avail = int(avail_np.sum())
    else:
        avail_t = torch.ones(nb, device=dev, dtype=torch.bool)
        n_avail = nb

    if n_avail == 0:
        z0 = torch.zeros(nb, device=dev, dtype=torch.float32)
        return z0, z0.clone()
    if n_avail == 1:
        one = avail_t.to(dtype=torch.float32)
        return one, one.clone()

    # 1. Exact median + MAD robust bath standardization over unexcluded blocks ONLY (zero CPU sync!)
    # Optional top-trimming (bath_trim_top_frac in (0, 0.5)) prevents multi-clause competing clusters
    # inside a small pre-filtered Stage-1.5 candidate pool from inflating their own background MAD.
    sub_av = t[:, :, avail_t] if n_avail < nb else t  # [H, Lp, n_avail]
    s_sorted = torch.sort(sub_av, dim=-1).values
    trim_f = float(bath_trim_top_frac)
    if 0.0 < trim_f < 0.5 and n_avail >= 8:
        n_bg = max(4, int(round((1.0 - trim_f) * float(n_avail))))
        bg_sorted = s_sorted[..., :n_bg]
    else:
        n_bg = n_avail
        bg_sorted = s_sorted
    mid = n_bg // 2
    if (n_bg & 1) == 1:
        med = bg_sorted[..., mid : mid + 1]
    else:
        med = 0.5 * (bg_sorted[..., mid - 1 : mid] + bg_sorted[..., mid : mid + 1])

    abs_sorted = torch.sort((bg_sorted - med).abs(), dim=-1).values
    if (n_bg & 1) == 1:
        mad_raw = abs_sorted[..., mid : mid + 1]
    else:
        mad_raw = 0.5 * (abs_sorted[..., mid - 1 : mid] + abs_sorted[..., mid : mid + 1])
    mad = 1.4826 * mad_raw
    std_raw = bg_sorted.std(dim=-1, unbiased=False, keepdim=True)
    scale = torch.where(mad > 1e-6, mad, std_raw.clamp_min(1e-6))
    z_av = ((sub_av - med) / scale).clamp(-20.0, 20.0)

    # 2. Boltzmann Gibbs probabilities p = softmax(beta * z_av)
    beta = max(0.25, float(boltzmann_beta))
    logits = beta * z_av
    logits = logits - logits.amax(dim=-1, keepdim=True)
    p_av = torch.exp(logits)
    p_av = p_av / p_av.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if n_avail < nb:
        p_full = torch.zeros((H, Lp, nb), device=dev, dtype=torch.float32)
        p_full[:, :, avail_t] = p_av
    else:
        p_full = p_av

    # 3. Exact linear-interpolated temporal q75 sink subtraction across probe tokens u (CUDA/MPS/CPU identical!)
    if Lp >= 4:
        pos75 = 0.75 * float(Lp - 1)
        lo_q = int(math.floor(pos75))
        hi_q = int(math.ceil(pos75))
        frac_q = pos75 - float(lo_q)
        sp_s = torch.sort(p_full, dim=1).values
        bg_p = sp_s[:, lo_q : lo_q + 1, :] * (1.0 - frac_q) + sp_s[:, hi_q : hi_q + 1, :] * frac_q
        sz_s = torch.sort(z_av, dim=1).values
        bg_z = (sz_s[:, lo_q : lo_q + 1, :] * (1.0 - frac_q) + sz_s[:, hi_q : hi_q + 1, :] * frac_q).clamp_min(0.0)
        dp = (p_full - bg_p).clamp_min(0.0)
        dz_av = (z_av - bg_z).clamp_min(0.0)
    else:
        dp = p_full.clamp_min(0.0)
        dz_av = z_av.clamp_min(0.0)

    # 4. Sparse head aggregation over dim=0
    if head_agg == "max":
        ev_p = dp.amax(dim=0)
        ev_z_av = dz_av.amax(dim=0)
    elif head_agg == "top2":
        k_h = min(2, H)
        ev_p = torch.topk(dp, k=k_h, dim=0).values.mean(dim=0)
        ev_z_av = torch.topk(dz_av, k=k_h, dim=0).values.mean(dim=0)
    elif head_agg == "mean":
        ev_p = dp.mean(dim=0)
        ev_z_av = dz_av.mean(dim=0)
    else:
        raise ValueError(f"Unsupported head_agg={head_agg!r}")

    if n_avail < nb:
        ev_p = ev_p.masked_fill(~avail_t.unsqueeze(0), 0.0)
        ev_z = torch.zeros((Lp, nb), device=dev, dtype=torch.float32)
        ev_z[:, avail_t] = ev_z_av
    else:
        ev_z = ev_z_av

    # 5. Fully vectorized Signal 1 (unicity_e) & Signal 2 (basin_e) over ALL probe tokens u in parallel!
    zt = max(0.25, float(z_thresh))
    zt2 = zt * zt
    pr_cap = max(2.0, 0.25 * float(n_avail))

    top1_p, p_star = ev_p.max(dim=-1)  # [Lp], [Lp]
    top1_z = ev_z.amax(dim=-1)         # [Lp]
    if block_ids is not None:
        pos_all = torch.as_tensor(block_ids, dtype=torch.long, device=dev)
        if int(pos_all.numel()) != nb:
            raise ValueError(f"Expected block_ids length {nb}, got {int(pos_all.numel())}")
        star_pos = pos_all[p_star]
    else:
        pos_all = torch.arange(nb, device=dev, dtype=torch.long)
        star_pos = p_star

    if pad <= 0:
        idx_all = torch.arange(nb, device=dev, dtype=torch.long)
        non_adj = avail_t.unsqueeze(0) & (idx_all.unsqueeze(0) != p_star.unsqueeze(1))
    else:
        non_adj = avail_t.unsqueeze(0) & ((pos_all.unsqueeze(0) - star_pos.unsqueeze(1)).abs() > int(pad))

    has_non_adj = non_adj.any(dim=-1)
    masked_vp = ev_p.masked_fill(~non_adj, float("-inf"))
    second = torch.where(has_non_adj, masked_vp.amax(dim=-1), torch.zeros_like(top1_p))
    sh = ((top1_p - second) / (top1_p + 1e-12)).clamp(0.0, 1.0)
    g = sh.pow(4)
    act = (top1_z * top1_z) / (top1_z * top1_z + zt2)
    valid_u = (top1_p > 1e-12) & (top1_z > 1e-9) & (g > 1e-12)
    w_u = torch.where(valid_u, act * g, torch.zeros_like(g))
    unicity_e = (w_u.unsqueeze(1) * ev_p).sum(dim=0)

    ex = (ev_z - zt).clamp_min(0.0)
    s1 = ex.sum(dim=-1)
    ex2 = ex * ex
    s1_2 = ex2.sum(dim=-1)
    s2_2 = (ex2 * ex2).sum(dim=-1).clamp_min(1e-12)
    pr_u = (s1_2 * s1_2) / s2_2
    conc = torch.where(
        (s1 > 1e-9) & (pr_u < pr_cap),
        (1.0 - pr_u / pr_cap).clamp_min(0.0),
        torch.zeros_like(pr_u),
    )
    basin_e = (conc.unsqueeze(1) * ex2).sum(dim=0)
    return unicity_e, basin_e


def fold_probe_layer_energies(
    scores_l: torch.Tensor | np.ndarray,
    *,
    excluded: set[int] | None = None,
    head_agg: str = "top2",
    pad: int = 1,
    z_thresh: float = 1.5,
    boltzmann_beta: float = 2.5,
    block_ids: Sequence[int] | torch.Tensor | None = None,
    bath_trim_top_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless Boltzmann sink-free ``(unicity_energy, basin_energy)`` for ONE layer ``[H, L_p, N_tot]``.

    Runs fully vectorized on ``scores_l.device`` (CUDA/MPS/CPU) with zero per-token Python loops and
    returns 1D FP64 NumPy vectors ``(unicity_e, basin_e)`` of length ``N_tot``.
    """
    ue, be = _fold_probe_layer_energies_torch(
        scores_l,
        excluded=excluded,
        head_agg=head_agg,
        pad=pad,
        z_thresh=z_thresh,
        boltzmann_beta=boltzmann_beta,
        block_ids=block_ids,
        bath_trim_top_frac=bath_trim_top_frac,
    )
    return (
        ue.detach().cpu().numpy().astype(np.float64, copy=False),
        be.detach().cpu().numpy().astype(np.float64, copy=False),
    )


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
    # Two-stage radar -> Stage-1.5 exact cold-token + coherent-pair Pre-RoPE refinement -> Stage-2 O(1) Q2 lock
    use_fold_context_probe: bool = True
    stage1_top_m: int = 20
    use_stage15_token_refine: bool = True
    stage15_coarse_k: int = 48
    stage15_max_coarse: int = 96
    stage15_blend_weight: float = 0.65
    stage15_pair_blend: float = 0.50
    stage15_bath_trim_frac: float = 0.25
    use_stage15_coherence_capital_blend: bool = True
    use_stage2_q2_lock: bool = True
    focus_probe_left: int = 14
    focus_probe_right: int = 18
    use_wave_refractory: bool = True
    # Phase B2: Uncertainty-driven Mirror-Symmetric Silent Q3 Deliberation
    enable_deliberation: bool = True
    delib_pr_thresh: float = 3.5
    delib_margin_thresh: float = 0.35
    delib_max_candidates: int = 20
    delib_winner_margin: float = 0.28
    delib_multi_keep: int = 3
    delib_bracket_size: int = 4
    delib_tau_fast: float = 0.45
    # Phase B3: Significance-gated causal coherence-boundary snapping & clean-desk seam halo
    use_coherence_snap: bool = True
    max_snap: int = 16
    snap_z_thresh: float = 1.45
    snap_min_drop: float = 0.04
    blind_snap_max: int = 12
    blind_snap_z_thresh: float = 1.65
    blind_snap_min_drop: float = 0.06
    probe_seam: int = 6
    seam_halo: int = 10
    always_keep_window_tail: int = 0
    # Phase B4-Desk: Living CLR Coupled-Oscillator Clean-Desk Distillation (dK/dt != 0, CLR.lean)
    use_clr_desk_distill: bool = True
    clr_desk_steps: int = 40
    clr_desk_eta: float = 0.65
    clr_keep_thresh: float = 0.50
    clr_desk_order: str = "wave_chain"  # "wave_chain" or "chronological"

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
    clr_pruned_blocks: list[int] = field(default_factory=list)
    clr_k_final: dict[int, float] = field(default_factory=dict)
    selected_hot_entries: list[int] = field(default_factory=list)
    hot_memory_alignments: dict[int, float] = field(default_factory=dict)
    write_coherence_capital: float = 0.0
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

    def _prefetch_snapped_spans(
        self,
        cache: FoldKVCache,
        block_specs: Sequence[tuple[int, int | None]],
        doc_len: int,
        *,
        probe_layers: Sequence[int],
        snap_cache: dict[tuple[int, int | None], tuple[int, int]] | None,
        excluded_blocks: set[int] | None = None,
    ) -> None:
        if snap_cache is None or (not self.config.use_coherence_snap) or self.config.max_snap <= 0:
            return
        ex_set = {int(b) for b in excluded_blocks} if excluded_blocks else set()
        missing_peak: list[tuple[int, int | None]] = []
        missing_blind: list[tuple[int, int | None]] = []
        seen_m: set[tuple[int, int | None]] = set()
        for bi, pk in block_specs:
            if int(bi) in ex_set:
                continue
            key = (int(bi), None if pk is None else int(pk))
            if key not in snap_cache and key not in seen_m:
                seen_m.add(key)
                if pk is None:
                    missing_blind.append(key)
                else:
                    missing_peak.append(key)
        if missing_peak:
            snapped_p = _snap_blocks_batch(
                cache,
                missing_peak,
                doc_len,
                probe_layers=probe_layers,
                max_snap=self.config.max_snap,
                snap_z_thresh=self.config.snap_z_thresh,
                snap_min_drop=self.config.snap_min_drop,
                excluded_blocks=ex_set or None,
            )
            for key, span in zip(missing_peak, snapped_p):
                snap_cache[key] = span
        if missing_blind:
            snapped_b = _snap_blocks_batch(
                cache,
                missing_blind,
                doc_len,
                probe_layers=probe_layers,
                max_snap=min(int(self.config.max_snap), int(self.config.blind_snap_max)),
                snap_z_thresh=max(float(self.config.snap_z_thresh), float(self.config.blind_snap_z_thresh)),
                snap_min_drop=max(float(self.config.snap_min_drop), float(self.config.blind_snap_min_drop)),
                excluded_blocks=ex_set or None,
            )
            for key, span in zip(missing_blind, snapped_b):
                snap_cache[key] = span

    def _block_token_span(
        self,
        cache: FoldKVCache,
        block_idx: int,
        doc_len: int,
        *,
        probe_layers: Sequence[int],
        for_probe: bool,
        peak_doc_pos: int | None = None,
        snap_cache: dict[tuple[int, int | None], tuple[int, int]] | None = None,
        excluded_blocks: set[int] | None = None,
    ) -> tuple[int, int]:
        S = int(cache.fold_config.sink_tokens)
        B_blk = int(cache.fold_config.block_size)
        s0 = max(S, S + int(block_idx) * B_blk)
        e0 = min(int(doc_len), s0 + B_blk)
        if self.config.use_coherence_snap and self.config.max_snap > 0:
            key = (int(block_idx), None if peak_doc_pos is None else int(peak_doc_pos))
            if snap_cache is not None and key in snap_cache:
                s_sn, e_sn = snap_cache[key]
            else:
                eff_max = (
                    min(int(self.config.max_snap), int(self.config.blind_snap_max))
                    if peak_doc_pos is None
                    else int(self.config.max_snap)
                )
                eff_z = (
                    max(float(self.config.snap_z_thresh), float(self.config.blind_snap_z_thresh))
                    if peak_doc_pos is None
                    else float(self.config.snap_z_thresh)
                )
                eff_drop = (
                    max(float(self.config.snap_min_drop), float(self.config.blind_snap_min_drop))
                    if peak_doc_pos is None
                    else float(self.config.snap_min_drop)
                )
                s_sn, e_sn = snap_block_to_coherence_boundaries(
                    cache,
                    block_idx,
                    doc_len,
                    probe_layers=probe_layers,
                    max_snap=eff_max,
                    snap_z_thresh=eff_z,
                    snap_min_drop=eff_drop,
                    peak_doc_pos=peak_doc_pos,
                    excluded_blocks=excluded_blocks,
                )
                if snap_cache is not None:
                    snap_cache[key] = (s_sn, e_sn)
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
        extra_stage15_blocks: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Run ONE read-only ``Q·K + K·K`` Pre-RoPE IR Boltzmann radar probe (+ Stage-1.5 cold-token refinement).

        Accumulates all layer energies directly on device (zero per-layer CPU copies), then optionally
        runs Stage-1.5 exact single-token Pre-RoPE IR scoring over the top-``M_coarse`` candidate pool
        reusing the exact same ``(q_pre, k_pre)`` pass. Strictly zero mutation to ``cache``.
        Returns ``(combined_unicity, combined_basin, n_tot)``.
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

        uq_tot_t: torch.Tensor | None = None
        bq_tot_t: torch.Tensor | None = None
        uk_tot_t: torch.Tensor | None = None
        bk_tot_t: torch.Tensor | None = None
        active_layers: list[int] = []
        n_tot = 0
        for li in probe_layers:
            if li not in q_map or li not in k_map:
                continue
            q_pre_l, sc_l = q_map[li]
            k_pre_l = k_map[li]
            if not (bool(torch.isfinite(q_pre_l).all().item()) and bool(torch.isfinite(k_pre_l).all().item())):
                raise RuntimeError(
                    f"Non-finite probe activations captured at layer {li} during FoldReasoningEngine.probe_archive."
                )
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
            uq_t, bq_t = _fold_probe_layer_energies_torch(
                sc_q[0],
                excluded=excluded,
                head_agg=self.config.head_agg,
                pad=self.config.sharpness_pad,
                z_thresh=self.config.z_thresh,
                boltzmann_beta=self.config.boltzmann_beta,
            )
            uk_t, bk_t = _fold_probe_layer_energies_torch(
                sc_k[0],
                excluded=excluded,
                head_agg="max",
                pad=self.config.sharpness_pad,
                z_thresh=self.config.z_thresh,
                boltzmann_beta=self.config.boltzmann_beta,
            )
            if uq_tot_t is None or bq_tot_t is None or uk_tot_t is None or bk_tot_t is None:
                uq_tot_t = torch.zeros(n_l, device=uq_t.device, dtype=torch.float32)
                bq_tot_t = torch.zeros(n_l, device=uq_t.device, dtype=torch.float32)
                uk_tot_t = torch.zeros(n_l, device=uq_t.device, dtype=torch.float32)
                bk_tot_t = torch.zeros(n_l, device=uq_t.device, dtype=torch.float32)
                n_tot = n_l
            if int(uq_t.numel()) == n_tot:
                uq_tot_t = uq_tot_t + uq_t
                bq_tot_t = bq_tot_t + bq_t
                uk_tot_t = uk_tot_t + uk_t
                bk_tot_t = bk_tot_t + bk_t
                active_layers.append(int(li))

        if uq_tot_t is None or bq_tot_t is None or uk_tot_t is None or bk_tot_t is None or not active_layers:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, 0

        uq_tot = uq_tot_t.detach().cpu().numpy().astype(np.float64, copy=False)
        bq_tot = bq_tot_t.detach().cpu().numpy().astype(np.float64, copy=False)
        uk_tot = uk_tot_t.detach().cpu().numpy().astype(np.float64, copy=False)
        bk_tot = bk_tot_t.detach().cpu().numpy().astype(np.float64, copy=False)

        # Dimensionless fusion of Q·K (asymmetric query attention) and K·K (symmetric entity resonance)
        comb_u = _norm_pos(uk_tot) + _norm_pos(uq_tot) + 0.5 * _norm_pos(bk_tot) + 0.25 * _norm_pos(bq_tot)
        comb_b = _norm_pos(bk_tot) + 0.5 * _norm_pos(bq_tot)
        ex_set = excluded or set()
        if ex_set:
            for ex in ex_set:
                if 0 <= ex < n_tot:
                    comb_u[ex] = 0.0
                    comb_b[ex] = 0.0

        # Stage 1.5: O(1) exact single-token Pre-RoPE IR refinement over scale-aware top-M_coarse blocks
        # (plus any caller-supplied extra_stage15_blocks, e.g., archive-wide Layer-0 rare-pair hits).
        # Reuses the exact same (q_map, k_map) forward pass with K-only cold unpack (eliminates 1/B dilution).
        extra_valid: list[int] = []
        if extra_stage15_blocks:
            extra_seen: set[int] = set()
            for bi in extra_stage15_blocks:
                bi_i = int(bi)
                if 0 <= bi_i < n_tot and bi_i not in ex_set and bi_i not in extra_seen:
                    extra_seen.add(bi_i)
                    extra_valid.append(bi_i)
        n_avail = n_tot - sum(1 for ex in ex_set if 0 <= ex < n_tot)
        if (
            self.config.use_stage15_token_refine
            and (n_tot > int(self.config.stage1_top_m) or bool(extra_valid))
            and n_avail >= 4
            and float(self.config.stage15_blend_weight) > 0.0
        ):
            scale_f = math.sqrt(max(1.0, float(n_tot) / 512.0))
            m_coarse = min(
                n_avail,
                max(
                    int(self.config.stage1_top_m),
                    min(int(self.config.stage15_max_coarse), int(round(float(self.config.stage15_coarse_k) * scale_f))),
                ),
            )
            ord_u = np.argsort(-comb_u, kind="mergesort").tolist()
            ord_b = np.argsort(-comb_b, kind="mergesort").tolist()
            cand_ids: list[int] = []
            cand_seen: set[int] = set()
            half_c = max(1, (m_coarse + 1) // 2)
            for bi in ord_u[:half_c] + ord_b[:m_coarse] + ord_u[:m_coarse]:
                bi_i = int(bi)
                if bi_i not in ex_set and bi_i not in cand_seen:
                    cand_seen.add(bi_i)
                    cand_ids.append(bi_i)
                if len(cand_ids) >= m_coarse:
                    break
            # Union caller-supplied archive-wide hits without evicting coarse top-M candidates
            if extra_valid:
                cap_tot = min(n_avail, m_coarse + 32)
                for bi_i in extra_valid:
                    if len(cand_ids) >= cap_tot:
                        break
                    if bi_i not in cand_seen:
                        cand_seen.add(bi_i)
                        cand_ids.append(bi_i)

            m_act = len(cand_ids)
            if m_act >= 2:
                cand_t = torch.tensor(cand_ids, dtype=torch.long, device=dev)
                uq15_t = torch.zeros(m_act, device=dev, dtype=torch.float32)
                bq15_t = torch.zeros(m_act, device=dev, dtype=torch.float32)
                uk15_t = torch.zeros(m_act, device=dev, dtype=torch.float32)
                bk15_t = torch.zeros(m_act, device=dev, dtype=torch.float32)
                n_ref_used = 0
                for li in active_layers:
                    q_pre_l, sc_l = q_map[li]
                    k_pre_l = k_map[li]
                    layer = cache.get_layer(li)
                    sc_qr, sc_kr = layer.score_cold_blocks_tokens(
                        q_pre_l,
                        k_pre_l,
                        cand_ids,
                        scaling=sc_l,
                        center_bath=self.config.center_bath,
                        local_pair_blend=self.config.stage15_pair_blend,
                    )
                    if int(sc_qr.shape[-1]) != m_act or int(sc_kr.shape[-1]) != m_act:
                        continue
                    uq_r, bq_r = _fold_probe_layer_energies_torch(
                        sc_qr[0],
                        head_agg=self.config.head_agg,
                        pad=self.config.sharpness_pad,
                        z_thresh=self.config.z_thresh,
                        boltzmann_beta=self.config.boltzmann_beta,
                        block_ids=cand_t,
                        bath_trim_top_frac=self.config.stage15_bath_trim_frac,
                    )
                    uk_r, bk_r = _fold_probe_layer_energies_torch(
                        sc_kr[0],
                        head_agg="max",
                        pad=self.config.sharpness_pad,
                        z_thresh=self.config.z_thresh,
                        boltzmann_beta=self.config.boltzmann_beta,
                        block_ids=cand_t,
                        bath_trim_top_frac=self.config.stage15_bath_trim_frac,
                    )
                    uq15_t = uq15_t + uq_r.to(device=dev)
                    bq15_t = bq15_t + bq_r.to(device=dev)
                    uk15_t = uk15_t + uk_r.to(device=dev)
                    bk15_t = bk15_t + bk_r.to(device=dev)
                    n_ref_used += 1

                if n_ref_used > 0:
                    uq15 = uq15_t.detach().cpu().numpy().astype(np.float64, copy=False)
                    bq15 = bq15_t.detach().cpu().numpy().astype(np.float64, copy=False)
                    uk15 = uk15_t.detach().cpu().numpy().astype(np.float64, copy=False)
                    bk15 = bk15_t.detach().cpu().numpy().astype(np.float64, copy=False)
                    u15_c = _norm_pos(uk15) + _norm_pos(uq15) + 0.5 * _norm_pos(bk15) + 0.25 * _norm_pos(bq15)
                    b15_c = _norm_pos(bk15) + 0.5 * _norm_pos(bq15)
                    cand_arr = np.asarray(cand_ids, dtype=np.int64)
                    w15_base = float(np.clip(self.config.stage15_blend_weight, 0.0, 1.0))

                    def _adaptive_c_weight(s1_sub: np.ndarray, s15_sub: np.ndarray) -> float:
                        if not self.config.use_stage15_coherence_capital_blend:
                            return w15_base
                        pr1_c, m1_c, pk1_c = compute_energy_uncertainty(s1_sub, top_m=m_act, pad=0)
                        pr15_c, m15_c, pk15_c = compute_energy_uncertainty(s15_sub, top_m=m_act, pad=0)
                        if pk1_c <= 1e-12 or pk15_c <= 1e-12:
                            return w15_base
                        cap_pr = max(2.0, 0.25 * float(m_act))
                        # Scale-invariant Coherence Capital C = I_phi * rho (margin * concentration)
                        c1 = m1_c * max(0.0, 1.0 - pr1_c / cap_pr)
                        c15 = m15_c * max(0.0, 1.0 - pr15_c / cap_pr)
                        if (c1 + c15) <= 1e-9:
                            return w15_base
                        return float(np.clip(c15 / (c1 + c15), 0.15, 0.85))

                    u_max = float(comb_u.max())
                    if u_max > 1e-12 and float(u15_c.max()) > 1e-12:
                        w15_u = _adaptive_c_weight(comb_u[cand_arr], u15_c)
                        u_bl = (1.0 - w15_u) * (comb_u / u_max)
                        u_bl[cand_arr] += w15_u * _norm_pos(u15_c)
                        comb_u = u_bl * u_max
                    elif extra_valid and u_max <= 1e-12 and float(u15_c.max()) > 1e-12:
                        comb_u[cand_arr] = _norm_pos(u15_c)

                    b_max = float(comb_b.max())
                    if b_max > 1e-12 and float(b15_c.max()) > 1e-12:
                        w15_b = _adaptive_c_weight(comb_b[cand_arr], b15_c)
                        b_bl = (1.0 - w15_b) * (comb_b / b_max)
                        b_bl[cand_arr] += w15_b * _norm_pos(b15_c)
                        comb_b = b_bl * b_max
                    elif extra_valid and b_max <= 1e-12 and float(b15_c.max()) > 1e-12:
                        comb_b[cand_arr] = _norm_pos(b15_c)

                    if ex_set:
                        for ex in ex_set:
                            if 0 <= ex < n_tot:
                                comb_u[ex] = 0.0
                                comb_b[ex] = 0.0

        return comb_u, comb_b, n_tot

    @staticmethod
    def _clip_span_against_excluded(
        lo: int,
        hi: int,
        *,
        excluded_blocks: set[int] | None,
        S_cfg: int,
        B_blk: int,
        L_doc: int,
        anchor_block: int | None = None,
    ) -> tuple[int, int]:
        """Strictly subtract every excluded cold-block token interval ``[S + eb*B, S + (eb+1)*B)`` from ``[lo, hi)``."""
        if not excluded_blocks or hi <= lo or B_blk <= 0:
            return lo, hi
        if anchor_block is not None and int(anchor_block) in excluded_blocks:
            return lo, lo
        cur_lo, cur_hi = int(lo), int(hi)
        for eb in sorted(excluded_blocks):
            if eb < 0:
                continue
            eb_lo = S_cfg + int(eb) * B_blk
            eb_hi = min(L_doc, eb_lo + B_blk)
            if eb_hi <= cur_lo or eb_lo >= cur_hi:
                continue
            if anchor_block is not None:
                if int(eb) < int(anchor_block):
                    cur_lo = max(cur_lo, eb_hi)
                elif int(eb) > int(anchor_block):
                    cur_hi = min(cur_hi, eb_lo)
                else:
                    return cur_lo, cur_lo
            else:
                if eb_lo <= cur_lo < eb_hi:
                    cur_lo = eb_hi
                elif eb_lo < cur_hi <= eb_hi:
                    cur_hi = eb_lo
                else:
                    # Excluded interval lies strictly inside (cur_lo, cur_hi): keep the longer side
                    if (eb_lo - cur_lo) >= (cur_hi - eb_hi):
                        cur_hi = eb_lo
                    else:
                        cur_lo = eb_hi
            if cur_hi <= cur_lo:
                return cur_lo, cur_lo
        return cur_lo, cur_hi

    @staticmethod
    def _subtract_excluded_tagged_intervals(
        tagged_intervals: list[tuple[int, int, int]],
        *,
        excluded_blocks: set[int] | None,
        S_cfg: int,
        B_blk: int,
        L_doc: int,
    ) -> list[tuple[int, int, int]]:
        """Subtract all excluded cold-block token intervals from every ``(lo, hi, wave_depth)`` desk span."""
        if not excluded_blocks or B_blk <= 0:
            return tagged_intervals
        ex_ranges = [
            (S_cfg + int(eb) * B_blk, min(L_doc, S_cfg + (int(eb) + 1) * B_blk))
            for eb in sorted(excluded_blocks)
            if int(eb) >= 0 and (S_cfg + int(eb) * B_blk) < L_doc
        ]
        if not ex_ranges:
            return tagged_intervals
        out: list[tuple[int, int, int]] = []
        for lo, hi, wd in tagged_intervals:
            pieces = [(int(lo), int(hi))]
            for eb_lo, eb_hi in ex_ranges:
                next_pieces: list[tuple[int, int]] = []
                for p_lo, p_hi in pieces:
                    if eb_hi <= p_lo or eb_lo >= p_hi:
                        next_pieces.append((p_lo, p_hi))
                    else:
                        if p_lo < eb_lo:
                            next_pieces.append((p_lo, eb_lo))
                        if eb_hi < p_hi:
                            next_pieces.append((eb_hi, p_hi))
                pieces = next_pieces
                if not pieces:
                    break
            for p_lo, p_hi in pieces:
                if p_hi > p_lo:
                    out.append((p_lo, p_hi, wd))
        return out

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
        snap_cache: dict[tuple[int, int | None], tuple[int, int]] | None = None,
        extra_hot_entries: Sequence[tuple[int, Sequence[int], float]] | None = None,
        excluded_blocks: set[int] | None = None,
    ) -> tuple[list[int], np.ndarray, float, float, float, dict[int, int]]:
        """Stage-2 ``O(1)`` exact-token ``Q2`` induction lock on ``<= M`` candidate blocks (zero cache mutation).

        Runs inside ``cache.bypass()`` + ``attach_living_reasoning(model)`` on a compact ``~600``-token
        mini-desk regardless of document length ``4K -> 262K``. Also extracts the exact document token
        index ``peak_doc_pos_by_blk[bi]`` receiving peak ``Q2`` induction attention inside each candidate
        block (zero extra matmuls) so Wave 2+ probes focus tightly on the matched bridge clause rather
        than surrounding filler prose. Optional ``extra_hot_entries`` ``(virtual_id, token_ids, k_weight)``
        participate symmetrically alongside cold blocks (with negative virtual IDs ``<= -1000``).
        Returns ``(ordered_cands, norm_energies_in_cand_order, pr, margin, raw_peak_mean, peak_doc_pos_by_blk)``.
        """
        ex_set = excluded_blocks or set()
        cands = sorted(set(int(b) for b in cand_blocks if int(b) not in ex_set))
        hot_list = list(extra_hot_entries) if extra_hot_entries else []
        if (len(cands) + len(hot_list)) <= 1 or not self.q2_layers:
            all_ids = cands + [int(v) for v, _, _ in hot_list]
            return all_ids, np.ones(len(all_ids), dtype=np.float64), 1.0, 1.0, 1.0, {}

        L_doc = len(doc_list)
        S_cfg = len(sink_ids)
        B_blk = int(cache.fold_config.block_size)
        halo = max(0, int(self.config.seam_halo))
        if cands:
            self._prefetch_snapped_spans(
                cache,
                [(bi, None) for bi in cands],
                L_doc,
                probe_layers=probe_layers,
                snap_cache=snap_cache,
                excluded_blocks=ex_set or None,
            )
        sub_ids: list[int] = list(sink_ids)
        sub_spans: list[tuple[int, int]] = []
        doc_offsets: list[int | None] = []
        valid_cands: list[int] = []
        for bi in cands:
            s_b, e_b = self._block_token_span(
                cache,
                bi,
                L_doc,
                probe_layers=probe_layers,
                for_probe=False,
                snap_cache=snap_cache,
                excluded_blocks=ex_set or None,
            )
            lo = max(S_cfg, s_b - halo)
            hi = min(L_doc, e_b + halo)
            lo, hi = self._clip_span_against_excluded(
                lo, hi, excluded_blocks=ex_set, S_cfg=S_cfg, B_blk=B_blk, L_doc=L_doc, anchor_block=bi
            )
            if hi <= lo:
                continue
            if valid_cands and sep_ids:
                sub_ids.extend(sep_ids)
            ns = len(sub_ids)
            sub_ids.extend(doc_list[lo:hi])
            sub_spans.append((ns, len(sub_ids)))
            doc_offsets.append(lo)
            valid_cands.append(bi)

        for v_id, h_toks, _k_w in hot_list:
            t_list = [int(t) for t in h_toks]
            if not t_list:
                continue
            if valid_cands and sep_ids:
                sub_ids.extend(sep_ids)
            ns = len(sub_ids)
            sub_ids.extend(t_list)
            sub_spans.append((ns, len(sub_ids)))
            doc_offsets.append(None)
            valid_cands.append(int(v_id))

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
            off_l = doc_offsets[bi_loc]
            if off_l is not None and e_l > s_l:
                rel_p = int(np.argmax(tok_acc[s_l:e_l]))
                peak_doc_pos_by_blk[bi_glob] = off_l + rel_p

        raw_peak_mean = float(np.mean(raw_peaks)) if raw_peaks else 0.0
        # Compute PR on squared coherence amplitude so tiny background tails never mask a sharp Q2 lock!
        pr, margin, _ = compute_energy_uncertainty(norm_e * norm_e, top_m=nb, pad=0)
        _, margin_lin, _ = compute_energy_uncertainty(norm_e, top_m=nb, pad=0)
        return valid_cands, norm_e, pr, margin_lin, raw_peak_mean, peak_doc_pos_by_blk

    @torch.no_grad()
    def _clr_distill_clean_desk(
        self,
        cache: FoldKVCache,
        doc_list: list[int],
        sink_ids: list[int],
        sep_ids: list[int],
        q_list: list[int],
        cand_blocks: list[int],
        block_intervals: dict[int, tuple[int, int]],
        wave_edges: list[tuple[int, int, float]],
        *,
        virtual_tokens: dict[int, list[int]] | None = None,
        vid_is_revision: dict[int, bool] | None = None,
        desk_edge_hook: Any | None = None,
    ) -> tuple[list[int], list[int], dict[int, float], set[int], dict[int, float]]:
        """Living Coupled-Oscillator ``CLR`` Clean-Desk Distillation (``dK/dt != 0``, ``CLR.lean``).

        Runs ONE silent ``Q2 + Q3`` forward pass over the collected candidate pool (up to
        ``max_selected_blocks + 2`` blocks, ``~350`` tokens) to measure structural entry alignment (``Q2``)
        and semantic answer alignment (``Q3``). Couples the discovered wavefront DAG as a bidirectional
        source-to-sink resonant cavity and evolves each block's coupling ``K_b(t)`` toward convergence
        via literal ``Foundation/Rung0_Substrate/CLR.lean`` dynamics (``clr_step``, critical
        bifurcation ``c* = 4/r = 0.578``).

        Blocks on the coherent question-to-answer resonant chain lock onto the positive ``CLR`` attractor
        (``K_b* > 0``); dead-end prose noise and off-chain distractors melt to ``K_b* -> 0`` and are
        pruned before Clean-Desk generation.
        Returns ``(kept_blocks, pruned_blocks, k_final_map, protected_blocks, c_align_map)``.
        """
        v_map = virtual_tokens or {}
        m = len(cand_blocks)
        if m <= 2 or (not self.q2_layers and not self.q3_layers):
            ones_c = {int(b): 1.0 for b in cand_blocks}
            return list(cand_blocks), [], {int(b): CLR_K_MAX for b in cand_blocks}, set(int(b) for b in cand_blocks), ones_c

        sub_ids: list[int] = list(sink_ids)
        sub_spans: list[tuple[int, int]] = []
        valid_blks: list[int] = []
        for bi in cand_blocks:
            bi_i = int(bi)
            if bi_i in v_map:
                toks_b = v_map[bi_i]
                if not toks_b:
                    continue
                if valid_blks and sep_ids:
                    sub_ids.extend(sep_ids)
                ns = len(sub_ids)
                sub_ids.extend(toks_b)
                sub_spans.append((ns, len(sub_ids)))
                valid_blks.append(bi_i)
            else:
                iv = block_intervals.get(bi_i)
                if iv is None or iv[1] <= iv[0]:
                    continue
                if valid_blks and sep_ids:
                    sub_ids.extend(sep_ids)
                ns = len(sub_ids)
                sub_ids.extend(doc_list[iv[0] : iv[1]])
                sub_spans.append((ns, len(sub_ids)))
                valid_blks.append(bi_i)

        nb = len(valid_blks)
        if nb <= 2:
            ones_c = {int(b): 1.0 for b in cand_blocks}
            return list(cand_blocks), [], {int(b): CLR_K_MAX for b in cand_blocks}, set(int(b) for b in cand_blocks), ones_c

        pre_cut = len(sub_ids)
        sub_ids.extend(q_list)
        dev = self.device
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
        for bi_loc, (s, e) in enumerate(sub_spans):
            t2b[0, s:e] = bi_loc + 1

        q2_set = set(self.q2_layers)
        q3_set = set(self.q3_layers)
        obs_layers = q2_set | q3_set

        q2_raw = np.zeros(nb, dtype=np.float64)
        q3_raw = np.zeros(nb, dtype=np.float64)
        n_q3_obs = 0
        with cache.bypass():
            with attach_living_reasoning(self.model):
                st = LIVING_SDPA_STATE
                reset_living_sdpa_state()
                st.active = True
                st.kv_pre_len = pre_cut
                st.num_blocks = nb
                st.tok_to_block = t2b
                st.radar_q_offset = pre_cut
                st.radar_layers = obs_layers
                st.bias_tensor = None
                st.mask_radar_with_bias = False
                st.capture_tok_peak = False
                try:
                    self.model(input_ids=torch.tensor([sub_ids], dtype=torch.long, device=dev), use_cache=False)
                    for li in self.q2_layers:
                        if li in st.radar_obs:
                            obs = st.radar_obs[li][0].cpu().numpy()
                            el = layer_sinkfree_energy(obs, head_agg=self.config.head_agg, pad=0)
                            mx = float(el.max())
                            if mx > 1e-9:
                                q2_raw += el / mx
                    for li in self.q3_layers:
                        if li in st.radar_obs:
                            # Final-token semantic attention across Q3 layers: [H, nb]
                            obs3 = st.radar_obs[li][0, :, -1, :].cpu().numpy().astype(np.float64, copy=False)
                            obs3 = np.nan_to_num(obs3, nan=0.0, posinf=0.0, neginf=0.0)
                            q3_raw += obs3.mean(axis=0)
                            n_q3_obs += 1
                finally:
                    reset_living_sdpa_state()

        if n_q3_obs > 0:
            q3_raw = q3_raw / float(n_q3_obs)
        if float(q3_raw.max()) <= 1e-9 and float(q2_raw.max()) <= 1e-9:
            ones_c = {int(b): 1.0 for b in cand_blocks}
            return list(cand_blocks), [], {int(b): CLR_K_MAX for b in cand_blocks}, set(int(b) for b in cand_blocks), ones_c

        q3_rel = np.maximum(0.0, q3_raw - float(q3_raw.min()))
        q3_norm = _norm_pos(q3_rel)
        q2_norm = _norm_pos(q2_raw)

        # Measure Coherence Capital of Q3 answer lock: C_Q3 = margin_Q3 * (1 - PR_Q3 / nb)
        pr_q3, m_q3, _ = compute_energy_uncertainty(q3_norm * q3_norm, top_m=nb, pad=0)
        c_q3 = m_q3 * max(0.0, 1.0 - pr_q3 / max(2.0, 0.5 * float(nb)))

        idx_of = {bi: idx for idx, bi in enumerate(valid_blks)}
        eff_wave_edges: list[tuple[int, int, float]] = list(wave_edges)
        has_verified_graph = False
        if desk_edge_hook is not None:
            refined_edges, has_verified_graph = desk_edge_hook(
                valid_blks,
                block_intervals,
                v_map,
                vid_is_revision or {},
                eff_wave_edges,
            )
            if refined_edges:
                eff_wave_edges = list(refined_edges)

        roots = {idx_of[dst] for src, dst, _ in eff_wave_edges if src == -1 and dst in idx_of}
        if not roots:
            roots = {int(np.argmax(q2_norm))}

        # Build directed wavefront adjacency with normalized bridge resonance weights
        children: dict[int, list[tuple[int, float]]] = {i: [] for i in range(nb)}
        parents: dict[int, list[tuple[int, float]]] = {i: [] for i in range(nb)}
        undir: dict[int, list[tuple[int, float]]] = {i: [] for i in range(nb)}
        for src, dst, w_e in eff_wave_edges:
            if src in idx_of and dst in idx_of and src != dst:
                u, v = idx_of[src], idx_of[dst]
                we = float(max(0.20, min(1.0, w_e)))
                children[u].append((v, we))
                parents[v].append((u, we))
                undir[u].append((v, we))
                undir[v].append((u, we))

        # Bidirectional cavity fields: forward from Wave-1 anchors, backward from Q3 answer anchors
        fwd = np.zeros(nb, dtype=np.float64)
        for r_idx in roots:
            fwd[r_idx] = max(0.90, float(q2_norm[r_idx]))
        for _ in range(nb):
            changed = False
            for u in range(nb):
                if fwd[u] <= 1e-6:
                    continue
                for v, we in children[u]:
                    cand_f = fwd[u] * max(0.75, we)
                    if cand_f > fwd[v] + 1e-9:
                        fwd[v] = cand_f
                        changed = True
            if not changed:
                break

        # Active entity-verified cavity regime (`v1.5.3`, Theorem 4(a)): whenever `desk_edge_hook`
        # actively verified bridges/revisions OR explicitly rejected twin-template edges
        # (`has_verified_graph=True`), restrict low-C_Q3 bwd protection, Q3 anchor locking, and
        # protected ancestry strictly to root-reachable nodes (`fwd > 1e-6`) so severed boilerplate
        # distractors, unreachable revision parents, and unrelated revisions melt cleanly to K -> 0!
        has_verified_bridge = bool(has_verified_graph)

        bwd = q3_norm.copy()
        if has_verified_bridge:
            for i in range(nb):
                if float(fwd[i]) <= 1e-6:
                    bwd[i] = 0.0
        # When Q3 is diffused across multiple hops (low C_Q3), protect strong Q2-locked multi-hop
        # bridge chains above the exact CLR bifurcation threshold c* = 4/r = 0.578 while dead-end
        # distractors remain below c* and melt to K -> 0.
        if c_q3 < 0.45:
            for u in range(nb):
                if has_verified_bridge and float(fwd[u]) <= 1e-6:
                    continue
                for v, we in children[u]:
                    if we >= 0.45:
                        bwd[v] = max(bwd[v], 0.85 * we)
        for _ in range(nb):
            changed = False
            for v in range(nb):
                if bwd[v] <= 1e-6:
                    continue
                for u, we in parents[v]:
                    if has_verified_bridge and float(fwd[u]) <= 1e-6:
                        continue
                    cand_b = bwd[v] * max(0.80, we)
                    if cand_b > bwd[u] + 1e-9:
                        bwd[u] = cand_b
                        changed = True
            if not changed:
                break

        # Bidirectional resonant cavity alignment c0_b = max(q3_b, sqrt(fwd_b * bwd_b))
        c_cav = np.sqrt(np.maximum(0.0, fwd * bwd))
        if has_verified_bridge:
            c0 = np.where(fwd > 1e-6, np.maximum(q3_norm, c_cav), 0.0)
        else:
            c0 = np.maximum(q3_norm, c_cav)

        # Evolve living couplings K_b(t) to fixed-point convergence via literal Foundation/Rung0_Substrate/CLR.lean!
        # Converging until max|dK| < 1e-3 (up to clr_desk_steps=40) enforces the exact c* = 4/r = 0.578 bifurcation.
        K = [1.0] * nb
        steps = max(1, int(self.config.clr_desk_steps))
        eta = float(self.config.clr_desk_eta)
        for _ in range(steps):
            c_eff: list[float] = []
            for i in range(nb):
                nbr_k = 0.0
                if c0[i] > 0.25 and undir[i]:
                    nbr_vals = [
                        we * (K[j] / CLR_K_MAX)
                        for j, we in undir[i]
                        if not (has_verified_bridge and float(fwd[j]) <= 1e-6)
                    ]
                    if nbr_vals:
                        nbr_k = max(nbr_vals)
                ci_val = min(1.0, max(0.0, 0.70 * float(c0[i]) + 0.30 * nbr_k))
                c_eff.append(ci_val)
            K_next = clr_step(K, c_eff, eta=eta, r=CLR_R, k_max=CLR_K_MAX)
            max_dk = max(abs(a - b) for a, b in zip(K_next, K))
            K = K_next
            if max_dk < 1e-3:
                break

        thresh = float(self.config.clr_keep_thresh)
        if has_verified_bridge:
            reach_idx = [i for i in range(nb) if float(fwd[i]) > 1e-6]
            q3_top = max(reach_idx, key=lambda i: (float(q3_norm[i]), -i)) if reach_idx else int(np.argmax(q3_norm))
        else:
            q3_top = int(np.argmax(q3_norm))
        # Always protect every Wave-1 root, the Q3 top-1 anchor, and the ancestor path back to Wave-1 roots
        must_keep = set(roots) | {q3_top}
        # Also protect any root-reachable active HOT revision wired via a verified subject edge!
        if has_verified_bridge and vid_is_revision:
            for i in range(nb):
                if float(fwd[i]) > 1e-6 and vid_is_revision.get(valid_blks[i], False):
                    must_keep.add(i)
        stack = list(must_keep)
        while stack:
            cur = stack.pop()
            for p_idx, _ in parents[cur]:
                if has_verified_bridge and float(fwd[p_idx]) <= 1e-6:
                    continue
                if p_idx not in must_keep:
                    must_keep.add(p_idx)
                    stack.append(p_idx)

        kept = [valid_blks[i] for i in range(nb) if (K[i] >= thresh or i in must_keep)]
        protected_blocks = {valid_blks[i] for i in must_keep}
        kept_set = set(kept)
        pruned = [b for b in valid_blks if b not in kept_set]
        k_map = {valid_blks[i]: round(float(K[i]), 4) for i in range(nb)}
        c_map = {valid_blks[i]: round(float(c0[i]), 4) for i in range(nb)}
        return kept, pruned, k_map, protected_blocks, c_map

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
            if ov * 100 >= 65 * blen:  # >= 65% of block genuinely already covered on desk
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
        excluded_blocks: set[int] | None = None,
        hot_memory_spans: Sequence[tuple[Any, ...]] | None = None,
        desk_edge_hook: Any | None = None,
    ) -> FoldReasoningResult:
        """Answer ``question_ids`` over an already-prefilled ``FoldKVCache`` with ZERO cache mutation.

        Optional Phase B4 persistent-memory arguments (strictly read-only on ``cache``):
          - ``excluded_blocks``: cold archive block indices cooled below threshold by living ``CLR``
            plasticity (excluded from active routing while remaining intact in the immutable cold archive).
          - ``hot_memory_spans``: ``(entry_id, token_ids, living_K)`` or
            ``(entry_id, token_ids, living_K, source_blocks, is_revision)`` consolidated/revision
            ``HOT`` memory entries that participate symmetrically in Stage-2 ``Q2`` induction,
            ``Q3`` Mirror Deliberation, multi-hop Wave 2+ bridge relay (with refractory wake over
            their already-consolidated ``source_blocks``), and ``CLR`` Clean-Desk distillation.
        """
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
        base_excluded: set[int] = {int(b) for b in excluded_blocks} if excluded_blocks else set()

        # Map optional Phase B4 hot memory entries to collision-free negative virtual block IDs (<= -1000)
        hot_virtual_entries: list[tuple[int, list[int], float]] = []
        vid_to_entry_id: dict[int, int] = {}
        vid_to_tokens: dict[int, list[int]] = {}
        vid_to_k: dict[int, float] = {}
        vid_to_src_blocks: dict[int, set[int]] = {}
        vid_is_revision: dict[int, bool] = {}
        if hot_memory_spans:
            for h_idx, item in enumerate(hot_memory_spans):
                eid = int(item[0])
                h_toks = item[1]
                h_k = float(item[2])
                h_src = tuple(int(b) for b in item[3]) if len(item) >= 4 and item[3] else ()
                h_rev = bool(item[4]) if len(item) >= 5 else False
                t_clean = [int(t) for t in h_toks]
                if not t_clean:
                    continue
                vid = -(1000 + h_idx)
                hot_virtual_entries.append((vid, t_clean, h_k))
                vid_to_entry_id[vid] = eid
                vid_to_tokens[vid] = t_clean
                vid_to_k[vid] = h_k
                vid_to_src_blocks[vid] = set(h_src)
                vid_is_revision[vid] = h_rev

        # Validate batch_size == 1 cleanly
        for li in probe_layers:
            ly = cache.get_layer(li)
            if ly.k_sink is not None and int(ly.k_sink.shape[0]) != 1:
                raise ValueError(f"FoldReasoningEngine requires batch_size == 1, got {int(ly.k_sink.shape[0])}")

        selected: list[int] = []
        visited: set[int] = set()
        covered_intervals: list[tuple[int, int]] = []
        wave_edges: list[tuple[int, int, float]] = []
        wave_depth_of: dict[int, int] = {}
        delib_rejected: set[int] = set()
        telemetry: list[WaveStepTelemetry] = []
        snap_cache: dict[tuple[int, int | None], tuple[int, int]] = {}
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

        peak_pos_by_blk: dict[int, int] = {}

        def _record_selected(bi: int) -> None:
            if bi not in visited:
                selected.append(bi)
                visited.add(bi)
                if bi in vid_to_tokens:
                    return
                s_b, e_b = self._block_token_span(
                    cache,
                    bi,
                    L_doc,
                    probe_layers=probe_layers,
                    for_probe=False,
                    peak_doc_pos=peak_pos_by_blk.get(bi),
                    snap_cache=snap_cache,
                    excluded_blocks=base_excluded or None,
                )
                halo = max(0, int(self.config.seam_halo))
                lo_c, hi_c = self._clip_span_against_excluded(
                    max(S_cfg, s_b - halo),
                    min(L_doc, e_b + halo),
                    excluded_blocks=base_excluded,
                    S_cfg=S_cfg,
                    B_blk=B_blk,
                    L_doc=L_doc,
                    anchor_block=bi,
                )
                if hi_c > lo_c:
                    covered_intervals.append((lo_c, hi_c))

        # --- WAVE 1: Stage-1 O(N_b) FoldKV Radar Probe -> Stage-2 O(1) Q2 Lock / B2 Mirror Delib ---
        t_w0 = time.perf_counter()
        u1, b1, n_tot = self.probe_archive(
            cache, sink_ids, q_list, probe_layers=probe_layers, excluded=base_excluded or None
        )
        if n_tot == 0 and not hot_virtual_entries:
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

        # Build Stage-1 top-M candidate pool (combining unicity + multi-basin peaks, skipping cooled blocks)
        top_m = min(int(self.config.stage1_top_m), n_tot)
        ord_u1 = [int(i) for i in np.argsort(-u1, kind="mergesort").tolist() if int(i) not in base_excluded]
        ord_b1 = [int(i) for i in np.argsort(-b1, kind="mergesort").tolist() if int(i) not in base_excluded]
        s1_cands_ordered: list[int] = []
        half_m = max(1, (top_m + 1) // 2)
        for bi in ord_u1[:half_m] + ord_b1[:top_m]:
            if int(bi) not in s1_cands_ordered:
                s1_cands_ordered.append(int(bi))
            if len(s1_cands_ordered) >= top_m:
                break

        if use_s2 and (len(s1_cands_ordered) + len(hot_virtual_entries)) >= 2:
            cands_w1, e2_w1, pr1, m_coh1, raw_peak1, pk_w1 = self._stage2_q2_minidesk(
                cache,
                doc_list,
                sink_ids,
                sep_ids,
                s1_cands_ordered,
                q_list,
                probe_layers=probe_layers,
                snap_cache=snap_cache,
                extra_hot_entries=hot_virtual_entries or None,
                excluded_blocks=base_excluded or None,
            )
            peak_pos_by_blk.update(pk_w1)
            # Modulate hot memory Q2 response gently by living coupling ratio (K / CLR_K_MAX >= 0.5 floor when HOT)
            if hot_virtual_entries and len(e2_w1) == len(cands_w1):
                e2_w1 = e2_w1.copy()
                for idx_c, cid in enumerate(cands_w1):
                    if cid in vid_to_k:
                        k_ratio = max(0.5, min(1.15, float(vid_to_k[cid]) / 2.4))
                        e2_w1[idx_c] *= k_ratio
            peak1 = float(e2_w1.max()) if len(e2_w1) else 0.0
            e2_w1_map = {int(cands_w1[i]): float(e2_w1[i]) for i in range(len(cands_w1))}
            ord_w1 = [cands_w1[i] for i in np.argsort(-e2_w1, kind="mergesort").tolist()]
        else:
            cands_w1 = s1_cands_ordered + [vid for vid, _, _ in hot_virtual_entries]
            pr1, m_coh1, peak1 = compute_energy_uncertainty(u1, top_m=32, pad=self.config.sharpness_pad)
            raw_peak1 = peak1
            e2_w1_map = {int(b): float(u1[int(b)]) for b in s1_cands_ordered if 0 <= int(b) < len(u1)}
            for vid, _, kv in hot_virtual_entries:
                e2_w1_map[vid] = max(peak1, 0.5) * min(1.0, kv / 2.4)
            ord_w1 = [vid for vid, _, _ in hot_virtual_entries] + [int(x) for x in ord_u1[:top_m]]

        # Sharp single-basin lock: requires BOTH crisp margin AND low Participation Ratio (PR)!
        # Multi-basin competing records (high PR, e.g. adversarial negation) always escalate to Q3 Mirror Delib.
        sharp_single_lock = (
            raw_peak1 >= (float(self.config.min_hop_raw_peak) if use_s2 else float(self.config.min_hop_energy))
            and m_coh1 >= float(self.config.delib_margin_thresh)
            and pr1 <= float(self.config.delib_pr_thresh)
        )

        frontier: list[int] = []
        t_delib_start = time.perf_counter()
        if use_delib and (not sharp_single_lock) and (n_tot + len(hot_virtual_entries)) > 2 and len(self.q3_layers) > 0:
            # Phase B2: Escalate top multi-basin competing blocks (and any active HOT memory entries) into Q3 Mirror Delib!
            c_k = min(int(self.config.delib_max_candidates), n_tot + len(hot_virtual_entries))
            delib_seed: list[int] = []
            for bi in ord_w1[:4] + [vid for vid, _, _ in hot_virtual_entries] + ord_b1[:c_k] + ord_u1[:c_k]:
                bi_i = int(bi)
                if bi_i not in delib_seed and bi_i not in base_excluded:
                    delib_seed.append(bi_i)
                if len(delib_seed) >= c_k:
                    break
            raw_doc_cands = sorted(b for b in delib_seed if b >= 0)
            raw_hot_cands = [b for b in delib_seed if b in vid_to_tokens]
            raw_cands = raw_doc_cands + raw_hot_cands
            halo_d = max(0, int(self.config.seam_halo))
            if raw_doc_cands:
                self._prefetch_snapped_spans(
                    cache,
                    [(bi, None) for bi in raw_doc_cands],
                    L_doc,
                    probe_layers=probe_layers,
                    snap_cache=snap_cache,
                    excluded_blocks=base_excluded or None,
                )
            sub_ids: list[int] = list(sink_ids)
            sub_spans: list[tuple[int, int]] = []
            valid_cands: list[int] = []
            for bi in raw_cands:
                if bi in vid_to_tokens:
                    toks_h = vid_to_tokens[bi]
                    if not toks_h:
                        continue
                    if valid_cands and sep_ids:
                        sub_ids.extend(sep_ids)
                    ns = len(sub_ids)
                    sub_ids.extend(toks_h)
                    sub_spans.append((ns, len(sub_ids)))
                    valid_cands.append(bi)
                    continue
                s_b, e_b = self._block_token_span(
                    cache,
                    bi,
                    L_doc,
                    probe_layers=probe_layers,
                    for_probe=False,
                    snap_cache=snap_cache,
                    excluded_blocks=base_excluded or None,
                )
                lo = max(S_cfg, s_b - halo_d)
                hi = min(L_doc, e_b + halo_d)
                lo, hi = self._clip_span_against_excluded(
                    lo, hi, excluded_blocks=base_excluded, S_cfg=S_cfg, B_blk=B_blk, L_doc=L_doc, anchor_block=bi
                )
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
                    q3_win = int(ranked_global[0])
                    q2_top = int(ord_w1[0]) if ord_w1 else q3_win
                    q2_max = max(float(e2_w1_map.get(q2_top, 0.0)), 1e-12)
                    q3_q2_ratio = float(e2_w1_map.get(q3_win, 0.0)) / q2_max
                    if q3_win == q2_top or q3_q2_ratio >= 0.45:
                        # Q3 semantic winner shares structural Q2 subject alignment (e.g. active vs negated record)
                        picks = [q3_win]
                        delib_rejected = set(delib_cands) - set(picks)
                    else:
                        # Q2-conservation law: Q3 jumped to a structurally unrelated block (e.g. distractor
                        # city in multi-hop QA); keep Q2's primary anchor alongside Q3 without evicting it!
                        picks = [q2_top, q3_win]
                        delib_rejected = set()
                else:
                    picks = ranked_global[: max(1, int(self.config.delib_multi_keep))]
                    if ord_w1 and int(ord_w1[0]) not in picks:
                        picks = [int(ord_w1[0])] + picks[: max(1, int(self.config.delib_multi_keep) - 1)]

                for p_b in picks:
                    _record_selected(p_b)
                    wave_edges.append((-1, int(p_b), 1.0))
                    wave_depth_of.setdefault(int(p_b), 1)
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
                wave_edges.append((-1, int(p_b), 1.0))
                wave_depth_of.setdefault(int(p_b), 1)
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
        # Allow a slightly wider search pool (+2 blocks) when living CLR distillation prunes dead branches before generation.
        search_cap = int(self.config.max_selected_blocks) + (2 if self.config.use_clr_desk_distill else 0)
        if enable_wavefront and int(self.config.max_hops) > 1:
            for wave_idx in range(2, int(self.config.max_hops) + 1):
                if (
                    not frontier
                    or len(selected) >= search_cap
                    or (len(visited) + len(delib_rejected)) >= n_tot
                ):
                    break
                next_frontier_scored: list[tuple[float, int]] = []
                for src in frontier:
                    if len(selected) >= search_cap:
                        break
                    if src in vid_to_tokens:
                        probe_toks = list(vid_to_tokens[src])
                        if not probe_toks:
                            continue
                        # Excitable refractory wake: exclude this HOT shortcut's already-consolidated
                        # source_blocks (and their +-1 neighbors) so Wave 2+ leaps forward into new hops!
                        src_wake = set(vid_to_src_blocks.get(src, ()))
                        if self.config.use_wave_refractory and n_tot >= 24:
                            for sb in list(src_wake):
                                if sb - 1 >= 0:
                                    src_wake.add(sb - 1)
                                if sb + 1 < n_tot:
                                    src_wake.add(sb + 1)
                        local_ex = base_excluded | src_wake | {v for v in visited if v >= 0} | {v for v in delib_rejected if v >= 0}
                    else:
                        use_focus_win = bool(
                            src in peak_pos_by_blk
                            and (self.config.focus_probe_left > 0 or self.config.focus_probe_right > 0)
                        )
                        # Use the unexpanded snapped coherence span (`for_probe=False`) whenever focus
                        # windowing is active so default `probe_seam > 0` never expands past coherence
                        # troughs (`Astra R1 P2-1`), and never unpack excluded neighbor blocks (`P1-7`)!
                        s_b, e_b = self._block_token_span(
                            cache,
                            src,
                            L_doc,
                            probe_layers=probe_layers,
                            for_probe=not use_focus_win,
                            peak_doc_pos=peak_pos_by_blk.get(src),
                            snap_cache=snap_cache,
                            excluded_blocks=base_excluded or None,
                        )
                        if use_focus_win and e_b > s_b:
                            # Coherence-clamped Q2 focus window (`v1.5.2`, Theorem 4(c)): focuses around
                            # peak `pk_p` without EVER crossing Phase-B3 coherence boundaries `[s_b, e_b)`!
                            pk_p = int(peak_pos_by_blk[src])
                            if s_b <= pk_p < e_b:
                                s_p = max(s_b, pk_p - int(self.config.focus_probe_left))
                                e_p = min(e_b, pk_p + int(self.config.focus_probe_right))
                            else:
                                s_p, e_p = s_b, e_b
                        else:
                            s_p, e_p = s_b, e_b
                        s_p, e_p = self._clip_span_against_excluded(
                            s_p, e_p, excluded_blocks=base_excluded, S_cfg=S_cfg, B_blk=B_blk, L_doc=L_doc, anchor_block=src
                        )
                        if e_p <= s_p:
                            continue
                        raw_s = S_cfg + src * B_blk
                        raw_e = min(L_doc, raw_s + B_blk)
                        local_ex = base_excluded | {v for v in visited if v >= 0} | {v for v in delib_rejected if v >= 0}
                        if s_p < raw_s and src - 1 >= 0:
                            local_ex.add(src - 1)
                        if e_p > raw_e and src + 1 < n_tot:
                            local_ex.add(src + 1)
                        probe_toks = doc_list[s_p:e_p]
                    # Excitable-medium refractory zone around all previously visited wavefront sites
                    # (eliminates seam ping-pong bounce between the two halves of already-visited clauses!)
                    if self.config.use_wave_refractory and n_tot >= 24:
                        for v_blk in visited:
                            if v_blk < 0:
                                continue
                            if v_blk - 1 >= 0:
                                local_ex.add(v_blk - 1)
                            if v_blk + 1 < n_tot:
                                local_ex.add(v_blk + 1)
                    # Exclude any block already substantially covered by previously selected spans (prevents backward bounce!)
                    for bi_chk in range(n_tot):
                        if bi_chk not in local_ex and self._overlaps_covered(bi_chk, S_cfg, B_blk, L_doc, covered_intervals):
                            local_ex.add(bi_chk)

                    if len(local_ex) >= n_tot:
                        continue

                    uh, bh, _ = self.probe_archive(
                        cache, sink_ids, probe_toks, probe_layers=probe_layers, excluded=local_ex
                    )
                    ord_uh = [int(i) for i in np.argsort(-uh, kind="mergesort").tolist() if int(i) not in local_ex and uh[int(i)] > 0.0]
                    ord_bh = [int(i) for i in np.argsort(-bh, kind="mergesort").tolist() if int(i) not in local_ex and bh[int(i)] > 0.0]
                    if not ord_uh and not ord_bh:
                        telemetry.append(
                            WaveStepTelemetry(
                                wave=wave_idx, source_block=src, picked_blocks=(), pr=1.0, margin=0.0, peak=0.0, raw_peak=0.0, halted_leaf=True
                            )
                        )
                        continue

                    n_cand_pool = len(set(ord_uh) | set(ord_bh))
                    top_m_h = min(int(self.config.stage1_top_m), n_cand_pool)
                    half_mh = max(1, (top_m_h + 1) // 2)
                    cands_h_in: list[int] = []
                    seen_h: set[int] = set()
                    for bi_h in ord_uh[:half_mh] + ord_bh[:top_m_h] + ord_uh[:top_m_h]:
                        if bi_h not in seen_h:
                            seen_h.add(bi_h)
                            cands_h_in.append(bi_h)
                        if len(cands_h_in) >= top_m_h:
                            break
                    unvisited_hot = [
                        (vid, toks_h, kv)
                        for vid, toks_h, kv in hot_virtual_entries
                        if vid not in visited and vid not in delib_rejected
                    ]
                    if use_s2 and (len(cands_h_in) + len(unvisited_hot)) >= 2:
                        cands_h, e2_h, pr_h, m_h, raw_peak_h, pk_h_map = self._stage2_q2_minidesk(
                            cache,
                            doc_list,
                            sink_ids,
                            sep_ids,
                            cands_h_in,
                            probe_toks,
                            probe_layers=probe_layers,
                            snap_cache=snap_cache,
                            extra_hot_entries=unvisited_hot or None,
                            excluded_blocks=base_excluded or None,
                        )
                        peak_pos_by_blk.update(pk_h_map)
                        if unvisited_hot and len(e2_h) == len(cands_h):
                            e2_h = e2_h.copy()
                            for idx_ch, cid_h in enumerate(cands_h):
                                if cid_h in vid_to_k:
                                    e2_h[idx_ch] *= max(0.5, min(1.15, float(vid_to_k[cid_h]) / 2.4))
                        peak_h = float(e2_h.max()) if len(e2_h) else 0.0
                        ord_h = [cands_h[i] for i in np.argsort(-e2_h, kind="mergesort").tolist()]
                        # Cap Wave-1 reference peak at 1.0 so an unusually bright Wave-1 proper noun never
                        # inflates stop_floor and prematurely halts legitimate multi-hop prose bridges!
                        stop_floor = max(
                            float(self.config.min_hop_raw_peak),
                            float(self.config.hop_stop_ratio) * min(raw_peak1, 1.0),
                        )
                        halt_val = raw_peak_h
                    else:
                        pr_h, m_h, peak_h = compute_energy_uncertainty(uh, top_m=32, pad=self.config.sharpness_pad)
                        raw_peak_h = peak_h
                        ord_h = cands_h_in
                        stop_floor = max(
                            float(self.config.min_hop_energy),
                            float(self.config.hop_stop_ratio) * min(raw_peak1, 1.0),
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

                    # Adaptive branching (`v1.5.2`, Theorem 4(c)): when living CLR distillation is active,
                    # admit secondary Q2 bridges within margin < 0.55 (`e2[1] > 0.45 * e2[0]`) so twin-template
                    # siblings cannot drop outgoing entity bridges; living CLR (`c* = 4/r`) melts dead ends!
                    branch_m_thresh = 0.55 if self.config.use_clr_desk_distill else 0.35
                    k_pick = (
                        min(int(self.config.wave_branch), 2)
                        if (wave_idx <= 3 and (m_h < branch_m_thresh or pr_h > 2.2))
                        else 1
                    )
                    picked_h: list[int] = []
                    edge_str = float(min(1.0, max(0.20, raw_peak_h / max(min(raw_peak1, 1.0), 0.25))))
                    for idx_pk, c_blk in enumerate(ord_h[:k_pick]):
                        if c_blk not in visited and len(selected) < search_cap:
                            _record_selected(c_blk)
                            picked_h.append(c_blk)
                            # Prioritize rank-1 high-resonance bridge discoveries on the next wave!
                            prio = float(raw_peak_h) * (1.0 if idx_pk == 0 else 0.75)
                            next_frontier_scored.append((prio, int(c_blk)))
                            wave_edges.append((int(src), int(c_blk), edge_str))
                            wave_depth_of.setdefault(int(c_blk), wave_idx)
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
                if not next_frontier_scored:
                    break
                hops_executed = wave_idx
                # Cap frontier width to 2 highest-resonance blocks per wave for bounded O(1) runtime
                next_frontier_scored.sort(key=lambda pair: (-pair[0], pair[1]))
                frontier = [blk for _, blk in next_frontier_scored[:2]]

        t_wf_end = time.perf_counter()

        # --- LIVING CLR CLEAN-DESK DISTILLATION & ASSEMBLY (Chronological or Wave-Chain, Seam-Halo Protected) ---
        halo = max(0, int(self.config.seam_halo))
        sel_doc_sorted = sorted(b for b in set(selected) if b >= 0)
        sel_hot_sorted = [b for b in selected if b in vid_to_tokens]
        # Only add unvisited HOT *revision* entries to CLR distillation (never pull unrelated unvisited
        # consolidated shortcuts onto another entity's Clean Desk, preventing false dependency linkage!).
        for vid, _, _ in hot_virtual_entries:
            if vid_is_revision.get(vid, False) and vid not in sel_hot_sorted and vid not in delib_rejected:
                sel_hot_sorted.append(vid)
        sel_all = sel_doc_sorted + sel_hot_sorted
        if sel_doc_sorted:
            self._prefetch_snapped_spans(
                cache,
                [(bi, peak_pos_by_blk.get(bi)) for bi in sel_doc_sorted],
                L_doc,
                probe_layers=probe_layers,
                snap_cache=snap_cache,
                excluded_blocks=base_excluded or None,
            )
        block_intervals: dict[int, tuple[int, int]] = {}
        for bi in sel_doc_sorted:
            s_b, e_b = self._block_token_span(
                cache,
                bi,
                L_doc,
                probe_layers=probe_layers,
                for_probe=False,
                peak_doc_pos=peak_pos_by_blk.get(bi),
                snap_cache=snap_cache,
                excluded_blocks=base_excluded or None,
            )
            lo = max(S_cfg, s_b - halo)
            hi = min(L_doc, e_b + halo)
            lo, hi = self._clip_span_against_excluded(
                lo, hi, excluded_blocks=base_excluded, S_cfg=S_cfg, B_blk=B_blk, L_doc=L_doc, anchor_block=bi
            )
            if hi > lo:
                block_intervals[bi] = (lo, hi)

        t_clr0 = time.perf_counter()
        clr_pruned: list[int] = []
        clr_k_map: dict[int, float] = {}
        clr_c_map: dict[int, float] = {}
        final_blocks = list(sel_all)
        if self.config.use_clr_desk_distill and len(sel_all) >= 3:
            final_blocks, clr_pruned, clr_k_map, protected_blocks, clr_c_map = self._clr_distill_clean_desk(
                cache,
                doc_list,
                sink_ids,
                sep_ids,
                q_list,
                sel_all,
                block_intervals,
                wave_edges,
                virtual_tokens=vid_to_tokens or None,
                vid_is_revision=vid_is_revision or None,
                desk_edge_hook=desk_edge_hook,
            )
            # Enforce max_selected_blocks budget while strictly preserving protected Wave-1 roots & Q3 ancestor path!
            max_sel = int(self.config.max_selected_blocks)
            if len(final_blocks) > max_sel:
                ranked_k = sorted(
                    final_blocks,
                    key=lambda b: (0 if b in protected_blocks else 1, -clr_k_map.get(b, 0.0), wave_depth_of.get(b, 99), b),
                )
                kept_cap = set(ranked_k[:max_sel])
                clr_pruned = sorted(set(clr_pruned) | (set(final_blocks) - kept_cap))
                final_blocks = sorted(kept_cap)
        t_clr1 = time.perf_counter()

        final_doc_blocks = sorted(b for b in final_blocks if b >= 0)
        final_hot_vids = [b for b in final_blocks if b in vid_to_tokens]
        # Compute live per-HOT-entry alignment in [0, 1] for persistent CLR plasticity updates
        hot_align_out: dict[int, float] = {}
        e2_norm_denom = max(float(max(e2_w1_map.values(), default=0.0)), 1e-9)
        for vid, eid in vid_to_entry_id.items():
            c_clr = float(clr_c_map.get(vid, 0.0))
            c_q2 = float(e2_w1_map.get(vid, 0.0)) / e2_norm_denom
            hot_align_out[eid] = round(max(0.0, min(1.0, max(c_clr, c_q2))), 4)

        # First merge any overlapping/touching doc intervals cleanly (zero duplicate tokens in either ordering!),
        # tracking the earliest discovery wave of each contiguous merged span.
        tagged_intervals: list[tuple[int, int, int]] = []
        for bi in final_doc_blocks:
            iv = block_intervals.get(bi)
            if iv is not None:
                tagged_intervals.append((iv[0], iv[1], int(wave_depth_of.get(bi, 99))))
        tail_keep = max(0, int(self.config.always_keep_window_tail))
        if tail_keep > 0 and L_doc > S_cfg:
            tagged_intervals.append((max(S_cfg, L_doc - tail_keep), L_doc, 100))
        if base_excluded:
            tagged_intervals = self._subtract_excluded_tagged_intervals(
                tagged_intervals, excluded_blocks=base_excluded, S_cfg=S_cfg, B_blk=B_blk, L_doc=L_doc
            )

        merged_tagged: list[tuple[int, int, int]] = []
        for lo, hi, wd in sorted(tagged_intervals, key=lambda x: (x[0], x[1])):
            if merged_tagged and lo <= merged_tagged[-1][1]:
                p_lo, p_hi, p_wd = merged_tagged[-1]
                merged_tagged[-1] = (p_lo, max(p_hi, hi), min(p_wd, wd))
            else:
                merged_tagged.append((lo, hi, wd))

        if self.config.clr_desk_order == "wave_chain":
            merged_tagged.sort(key=lambda x: (x[2], x[0]))
        merged_intervals: list[tuple[int, int]] = [(lo, hi) for lo, hi, _ in merged_tagged]

        selected_spans = merged_intervals
        desk_doc_ids: list[int] = list(sink_ids)
        # Assemble doc spans and any kept HOT consolidated/revision memory entries cleanly onto the desk
        for idx_iv, (lo, hi) in enumerate(merged_intervals):
            if idx_iv > 0 and sep_ids:
                desk_doc_ids.extend(sep_ids)
            desk_doc_ids.extend(doc_list[lo:hi])
        for vid in final_hot_vids:
            if (merged_intervals or vid != final_hot_vids[0]) and sep_ids:
                desk_doc_ids.extend(sep_ids)
            desk_doc_ids.extend(vid_to_tokens[vid])
        desk_ids = desk_doc_ids + q_list

        t_gen0 = time.perf_counter()
        with cache.bypass():
            text, gen, eos_hit = self._greedy_generate_clean_desk(desk_ids, max_new_tokens=max_new_tokens)
        t_end = time.perf_counter()

        # Scale-invariant Write Coherence Capital C_write in [0, 1] for Phase B4 sleep-consolidation gating
        m_eff = max(float(m_coh1), float(delib_margin) if delib_triggered else 0.0)
        pr_cap = max(4.0, float(max(2, len(cands_w1))))
        rho_eff = max(0.35, 1.0 - float(pr1) / pr_cap)
        raw_sig = min(1.0, max(0.0, float(raw_peak1) / 0.35))
        c_write = round(min(1.0, max(0.0, raw_sig * (0.45 + 0.55 * m_eff) * rho_eff)), 4)

        desk_doc_len = len(desk_doc_ids)
        return FoldReasoningResult(
            text=text,
            generated_ids=gen,
            eos_hit=eos_hit,
            selected_blocks=final_doc_blocks,
            selected_spans=selected_spans,
            hops_executed=hops_executed,
            wave_telemetry=telemetry,
            deliberation_triggered=delib_triggered,
            deliberation_passes=delib_passes,
            deliberation_margin=round(delib_margin, 4),
            deliberation_escalated_bracket=delib_bracket,
            deliberation_candidates=[b for b in delib_cands if b >= 0],
            clr_pruned_blocks=sorted(b for b in set(clr_pruned) if b >= 0),
            clr_k_final={b: v for b, v in clr_k_map.items() if b >= 0},
            selected_hot_entries=[vid_to_entry_id[v] for v in final_hot_vids if v in vid_to_entry_id],
            hot_memory_alignments=hot_align_out,
            write_coherence_capital=c_write,
            desk_tokens=len(desk_ids),
            doc_tokens=L_doc,
            compaction_ratio=round(float(L_doc) / max(1.0, float(desk_doc_len)), 2),
            timings_ms={
                "delib_ms": round((t_delib_end - t_delib_start) * 1000.0, 2),
                "wavefront_total_ms": round((t_wf_end - t_w0) * 1000.0, 2),
                "clr_distill_ms": round((t_clr1 - t_clr0) * 1000.0, 2),
                "clean_desk_gen_ms": round((t_end - t_gen0) * 1000.0, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
            },
        )
