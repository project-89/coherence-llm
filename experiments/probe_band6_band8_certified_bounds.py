"""Empirical Tightness & Soundness Probe for Band 6 (Certified Fold-KV Envelope)
and Band 8 (Exact O(N log N) Support Function & Greedy Argmax Certificate).

Tests exact mathematical inequalities on real activations of Qwen/Qwen2.5-1.5B-Instruct
(28 layers, 12 Q heads, 2 KV heads, d=128, rope_theta=1e6) across realistic long-context
prompts (buried passkey needle + natural prose continuation at L=4096 and L=16384):

  1. Soundness verification (zero tolerance):
       a_b^- <= a_t <= a_b^+  for 100% of cold tokens,
       p^T o_true <= sigma_O(p) for 100% of test directions.
  2. Logit half-width decomposition per layer (0..27):
       IR bounding-box slack vs UV Cauchy-Schwarz slack across 3 exact variants:
         - Band6-Exact       : B=32, Post-RoPE IR box + 1-scalar global UV norm d_b
         - Band6-PairUV      : B=32, Post-RoPE IR box + per-RoPE-pair UV norms
         - Band6-Sub8-PairUV : B_sub=8 (matches FoldKV M=4 sub-blocks), expanded IR + per-pair UV
  3. Certified cold-block mass-leakage ceiling rho_leak = sum(U_b) / (L_A + sum(U_b))
     and per-block provable prunability (fraction of blocks with U_b/(L_A+U_b) < 1e-2 / 1e-3).
  4. Active-set KIVI 3-bit perturbation vs pure cold-block uncertainty (exact tanh(Delta/4) term).
  5. Band 8 exact O(N log N) support function sigma_O(p), directional error ratio vs true error,
     relative-error certificate check, and Layer 27 top-16 greedy next-token argmax margin.
  6. Buried-needle ranking accuracy of Band 6 upper bound a_b^+ vs true max logit.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from coherence_llm.memory.quant import pack_kivi_groupwise, unpack_kivi_groupwise
from gates.bench_ruler_honest import _fallback_filler_text


def _ir_pair_mask(inv_freq: np.ndarray, block_size: int) -> np.ndarray:
    """Band 1 IR-band frequency pair mask: |theta_j| * max(B - 1, 1) < pi / 2."""
    return (np.abs(inv_freq) * max(block_size - 1, 1)) < (math.pi / 2.0)


def _pair_mask_to_dim_mask(pair_mask: np.ndarray) -> np.ndarray:
    """Qwen2 rotate-half convention: pair j couples dims (j, j + d/2)."""
    return np.concatenate([pair_mask, pair_mask], axis=0)


def _sigma_y_exact_batch(
    c: np.ndarray,
    r: np.ndarray,
    L: np.ndarray,
    U: np.ndarray,
    P: np.ndarray,
) -> np.ndarray:
    """Band 8 exact O(N log N) support function sigma_Y(p) for batch of directions P [M, d].

    Inputs:
      c : [N, d] ball centers
      r : [N]    ball radii (>= 0)
      L : [N]    positive lower mass bounds (> 0, scaled in log-space or normalized)
      U : [N]    positive upper mass bounds (>= L)
      P : [M, d] query directions

    Returns:
      sigma : [M] exact max_{y in Y} p^T y
    """
    # b[m, j] = p_m^T c_j + r_j ||p_m||
    p_norms = np.linalg.norm(P, axis=1, keepdims=True)  # [M, 1]
    B = P @ c.T + p_norms * r[None, :]  # [M, N]
    order = np.argsort(-B, axis=1)  # descending along N
    B_s = np.take_along_axis(B, order, axis=1)
    L_s = L[order]
    U_s = U[order]
    dM = U_s - L_s

    # k = 0: all at L_s
    num0 = np.sum(L_s * B_s, axis=1, keepdims=True)
    den0 = np.sum(L_s, axis=1, keepdims=True)

    # k = 1..N: prefix switched from L_s to U_s
    cum_num = np.cumsum(dM * B_s, axis=1)
    cum_den = np.cumsum(dM, axis=1)

    all_num = np.concatenate([num0, num0 + cum_num], axis=1)
    all_den = np.concatenate([den0, den0 + cum_den], axis=1)
    vals = all_num / np.maximum(all_den, 1e-300)
    return np.max(vals, axis=1)


def _compute_cold_block_envelopes(
    Q_h: np.ndarray,          # [d] = R(p_i) q_h / sqrt(d)
    K_cold: np.ndarray,       # [N_blk, B, d] post-RoPE keys
    V_cold: np.ndarray,       # [N_blk, B, d] values
    ir_pair_mask: np.ndarray, # [d/2] bool
    per_pair_uv: bool,
) -> dict[str, np.ndarray]:
    """Compute exact Band 6 cold-block bounds (a_minus, a_plus, c_b, r_b, slacks)."""
    N_blk, B, d = K_cold.shape
    half = d // 2
    dim_ir = _pair_mask_to_dim_mask(ir_pair_mask)
    uv_pairs = np.where(~ir_pair_mask)[0]

    # Post-RoPE IR bounding box
    K_ir = K_cold[:, :, dim_ir]  # [N_blk, B, d_ir]
    k_min = K_ir.min(axis=1)
    k_max = K_ir.max(axis=1)
    mu_b = 0.5 * (k_max + k_min)
    rho_b = 0.5 * (k_max - k_min)

    Q_ir = Q_h[dim_ir]
    center = mu_b @ Q_ir               # [N_blk]
    ir_slack = rho_b @ np.abs(Q_ir)    # [N_blk]

    if len(uv_pairs) == 0:
        uv_slack = np.zeros(N_blk, dtype=np.float64)
    elif not per_pair_uv:
        # Band 6 as written: 1 scalar global UV norm ceiling per block
        dim_uv = ~dim_ir
        Q_uv_norm = float(np.linalg.norm(Q_h[dim_uv]))
        d_b = np.linalg.norm(K_cold[:, :, dim_uv], axis=-1).max(axis=1)  # [N_blk]
        uv_slack = Q_uv_norm * d_b
    else:
        # Exact per-RoPE-pair Cauchy-Schwarz: sum_{j not in I} ||Q_[j]|| * max_{t in b} ||K_{t,[j]}||
        q_pair_norms = np.hypot(Q_h[uv_pairs], Q_h[uv_pairs + half])  # [n_uv]
        k_pair_norms = np.hypot(
            K_cold[:, :, uv_pairs], K_cold[:, :, uv_pairs + half]
        ).max(axis=1)  # [N_blk, n_uv]
        uv_slack = k_pair_norms @ q_pair_norms

    total_slack = ir_slack + uv_slack
    a_minus = center - total_slack
    a_plus = center + total_slack

    # Value ball (centroid + max L2 radius)
    c_b = V_cold.mean(axis=1)  # [N_blk, d]
    r_b = np.linalg.norm(V_cold - c_b[:, None, :], axis=-1).max(axis=1)  # [N_blk]

    # True logits inside each block for soundness check & tightness comparison
    true_logits = np.einsum("nbd,d->nb", K_cold, Q_h)  # [N_blk, B]
    true_max = true_logits.max(axis=1)
    true_min = true_logits.min(axis=1)

    return {
        "a_minus": a_minus,
        "a_plus": a_plus,
        "ir_slack": ir_slack,
        "uv_slack": uv_slack,
        "total_slack": total_slack,
        "c_b": c_b,
        "r_b": r_b,
        "true_max": true_max,
        "true_min": true_min,
        "true_logits": true_logits,
    }


def _kivi3_active_perturbation(
    q_h: np.ndarray,          # [d] raw query (pre-RoPE or post-RoPE norm is identical)
    Q_h: np.ndarray,          # [d] = R(p_i) q_h / sqrt(d)
    K_unfolded_pre: np.ndarray,   # [n_u, d] pre-RoPE unfolded keys
    K_unfolded_post: np.ndarray,  # [n_u, d] post-RoPE unfolded keys
    V_unfolded: np.ndarray,       # [n_u, d] unfolded values
    K_local_post: np.ndarray,     # [n_loc, d] exact FP16 sinks + local window keys
    V_local: np.ndarray,          # [n_loc, d] exact FP16 sinks + local window values
    cos_u: np.ndarray,            # [n_u, d] RoPE cos for unfolded positions
    sin_u: np.ndarray,            # [n_u, d] RoPE sin for unfolded positions
    head_kv_k_hat_pre: np.ndarray, # [n_u, d] unpacked KIVI-3 pre-RoPE keys
    head_kv_v_hat: np.ndarray,     # [n_u, d] unpacked KIVI-3 values
) -> dict[str, Any]:
    """Exact Band 6 active-set radius r_A and log-partition bounds under 3-bit KIVI on unfolded blocks."""
    d = Q_h.shape[0]
    half = d // 2
    q_norm_scaled = float(np.linalg.norm(Q_h))  # ||q|| / sqrt(d)

    # Apply exact RoPE to unpacked K_hat_pre (no rebasing inside native window: omega_t^* = 0)
    k_hat_rot = np.concatenate(
        [-head_kv_k_hat_pre[:, half:], head_kv_k_hat_pre[:, :half]], axis=-1
    )
    K_u_hat_post = head_kv_k_hat_pre * cos_u + k_hat_rot * sin_u

    # Active tokens = local (exact) + unfolded (3-bit KIVI quantized)
    K_act_hat = np.concatenate([K_local_post, K_u_hat_post], axis=0)
    V_act_hat = np.concatenate([V_local, head_kv_v_hat], axis=0)
    V_act_true = np.concatenate([V_local, V_unfolded], axis=0)

    a_tilde = K_act_hat @ Q_h  # [n_act]

    # Exact tokenwise error norms (0 on exact local sinks+window, >=0 on unfolded KIVI-3 blocks)
    eps_k = np.concatenate([
        np.zeros(K_local_post.shape[0], dtype=np.float64),
        np.linalg.norm(K_unfolded_post - K_u_hat_post, axis=-1),
    ])
    eps_v = np.concatenate([
        np.zeros(V_local.shape[0], dtype=np.float64),
        np.linalg.norm(V_unfolded - head_kv_v_hat, axis=-1),
    ])

    delta_plus = q_norm_scaled * eps_k
    delta_minus = -delta_plus

    # Softmax weights on a_tilde
    a_shift = a_tilde - a_tilde.max()
    exp_a = np.exp(a_shift)
    pi = exp_a / exp_a.sum()
    c_act = pi @ V_act_hat

    # Exact diameter max_{j,k in A} ||v_j - v_k||
    # Compute efficiently via ||v_j||^2 + ||v_k||^2 - 2 v_j.v_k
    v_sq = np.sum(V_act_true * V_act_true, axis=1)
    dist_sq = np.maximum(v_sq[:, None] + v_sq[None, :] - 2.0 * (V_act_true @ V_act_true.T), 0.0)
    v_diam = float(np.sqrt(dist_sq.max()))

    delta_span = float(delta_plus.max() - delta_minus.min())
    tanh_term = v_diam * math.tanh(delta_span / 4.0)
    v_quant_term = float(np.sum(pi * eps_v))
    r_act = tanh_term + v_quant_term

    # Log-partition bounds log Z_A^-, log Z_A^+
    m_minus = float((a_tilde + delta_minus).max())
    log_Z_minus = m_minus + math.log(float(np.sum(np.exp((a_tilde + delta_minus) - m_minus))))
    m_plus = float((a_tilde + delta_plus).max())
    log_Z_plus = m_plus + math.log(float(np.sum(np.exp((a_tilde + delta_plus) - m_plus))))

    return {
        "c_act": c_act,
        "r_act": r_act,
        "tanh_term": tanh_term,
        "v_quant_term": v_quant_term,
        "delta_span": delta_span,
        "v_diam": v_diam,
        "log_Z_minus": log_Z_minus,
        "log_Z_plus": log_Z_plus,
        "max_eps_k": float(eps_k.max()),
        "mean_eps_v_unfolded": float(eps_v[K_local_post.shape[0]:].mean()) if len(V_unfolded) > 0 else 0.0,
    }


def _build_prompts(tok: Any, lengths: list[int]) -> list[dict[str, Any]]:
    """Build deterministic real-prose prompts: buried passkey (niah) + natural continuation (prose)."""
    filler_text = _fallback_filler_text()
    filler_ids = tok.encode(filler_text, add_special_tokens=False)
    while len(filler_ids) < max(lengths) * 4 + 32000:
        filler_ids = filler_ids + filler_ids
    prompts: list[dict[str, Any]] = []

    passkeys = ["73941", "48219"]
    for L in lengths:
        n_each = 2 if L <= 4096 else 1
        for idx in range(n_each):
            # 1. Buried passkey needle at ~35% depth (guaranteed inside cold archive)
            pk = passkeys[idx % len(passkeys)]
            needle_str = f"\nThe secret vault passkey for archive sector {idx + 1} is {pk}. Remember {pk}.\n"
            q_str = f"\nQuestion: What is the secret vault passkey for archive sector {idx + 1}?\nAnswer: The passkey is "
            needle_ids = tok.encode(needle_str, add_special_tokens=False)
            q_ids = tok.encode(q_str, add_special_tokens=False)

            offset = idx * 3500 + (0 if L <= 4096 else 11000)
            body_budget = L - len(needle_ids) - len(q_ids)
            pre_len = int(0.35 * body_budget)
            post_len = body_budget - pre_len
            pre_ids = filler_ids[offset : offset + pre_len]
            post_ids = filler_ids[offset + pre_len : offset + pre_len + post_len]
            full_ids = pre_ids + needle_ids + post_ids + q_ids
            assert len(full_ids) == L
            prompts.append({
                "name": f"niah_{L}_{idx}",
                "kind": "niah",
                "length": L,
                "input_ids": full_ids,
                "needle_pos_range": [pre_len, pre_len + len(needle_ids)],
                "passkey": pk,
            })

            # 2. Natural prose continuation (no synthetic needle)
            p_offset = offset + 18000
            prose_ids = filler_ids[p_offset : p_offset + L]
            assert len(prose_ids) == L
            prompts.append({
                "name": f"prose_{L}_{idx}",
                "kind": "prose",
                "length": L,
                "input_ids": prose_ids,
                "needle_pos_range": None,
                "passkey": None,
            })
    return prompts


def _logsumexp(x: np.ndarray) -> float:
    if x.size == 0:
        return -math.inf
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading {args.model} on {device}...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True
    ).to(device)
    model.eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    gqa_rep = n_q // n_kv
    d = cfg.hidden_size // n_q
    inv_freq = model.model.rotary_emb.inv_freq.detach().cpu().numpy().astype(np.float64)
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | L={n_layers}, Hq={n_q}, Hkv={n_kv}, d={d}")

    ir_mask_32 = _ir_pair_mask(inv_freq, 32)
    ir_mask_8 = _ir_pair_mask(inv_freq, 8)
    print(
        f"IR dims: B=32 -> {int(ir_mask_32.sum())*2}/{d} ({100*ir_mask_32.mean():.1f}%), "
        f"B_sub=8 -> {int(ir_mask_8.sum())*2}/{d} ({100*ir_mask_8.mean():.1f}%)"
    )

    lengths = [int(x) for x in args.lengths.split(",")]
    prompts = _build_prompts(tok, lengths)

    # Pre-extract o_proj weights [n_layers, d_model, d_model] in float64 on CPU lazily per layer
    W_lm = model.lm_head.weight.detach().cpu().float().numpy()  # [V, d_model]
    final_norm_w = model.model.norm.weight.detach().cpu().float().numpy()  # [d_model]
    rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    rng = np.random.default_rng(args.seed)
    # 16 fixed random unit directions in R^{d_model} for Band 8 support function probes
    P_rand = rng.normal(0.0, 1.0, size=(16, cfg.hidden_size))
    P_rand /= np.linalg.norm(P_rand, axis=1, keepdims=True)

    S_sink = args.sinks
    W_win = args.window
    B_blk = 32
    k_unfold = args.top_k

    variant_specs = [
        ("band6_exact_b32", 32, ir_mask_32, False),
        ("band6_pair_uv_b32", 32, ir_mask_32, True),
        ("band6_sub8_pair_uv", 8, ir_mask_8, True),
    ]

    soundness_checks = {
        "token_logit_bound_checked": 0,
        "token_logit_bound_violations": 0,
        "partition_bound_checked": 0,
        "partition_bound_violations": 0,
        "support_func_checked": 0,
        "support_func_violations": 0,
        "max_soundness_margin_violation": 0.0,
    }

    prompt_results: list[dict[str, Any]] = []
    sf_timing_ms: dict[str, list[float]] = {str(L): [] for L in lengths}

    for pr in prompts:
        L = pr["length"]
        print(f"\n=== Prompt {pr['name']} (L={L}, kind={pr['kind']}) ===")
        t_pr = time.perf_counter()
        input_ids = torch.tensor([pr["input_ids"]], dtype=torch.long, device=device)

        # Capture exact q_proj(last), k_proj(all), v_proj(all) via chunked prefill (zero MPS OOM at 16K!)
        captured_q_last: dict[int, torch.Tensor] = {}
        captured_k_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers)}
        captured_v_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_layers)}
        final_layer_state: dict[str, torch.Tensor] = {}
        is_last_chunk = {"flag": False}

        hooks = []
        for l_idx in range(n_layers):
            attn_m = model.model.layers[l_idx].self_attn
            def _make_q_hook(idx: int):
                def _hook(mod, inp, out):
                    if is_last_chunk["flag"]:
                        captured_q_last[idx] = out[0, -1].detach().cpu().float()
                return _hook
            def _make_k_hook(idx: int):
                def _hook(mod, inp, out):
                    captured_k_chunks[idx].append(out[0].detach().cpu().half())
                return _hook
            def _make_v_hook(idx: int):
                def _hook(mod, inp, out):
                    captured_v_chunks[idx].append(out[0].detach().cpu().half())
                return _hook
            hooks.append(attn_m.q_proj.register_forward_hook(_make_q_hook(l_idx)))
            hooks.append(attn_m.k_proj.register_forward_hook(_make_k_hook(l_idx)))
            hooks.append(attn_m.v_proj.register_forward_hook(_make_v_hook(l_idx)))

        def _final_layer_hook(mod, inp, out):
            if is_last_chunk["flag"]:
                out_t = out[0] if isinstance(out, tuple) else out
                final_layer_state["layer_out_last"] = out_t[0, -1].detach().cpu().float()

        hooks.append(model.model.layers[n_layers - 1].register_forward_hook(_final_layer_hook))

        chunk_sz = 1024
        past_kv = None
        last_logits = None
        with torch.no_grad():
            for start in range(0, L, chunk_sz):
                end = min(L, start + chunk_sz)
                is_last_chunk["flag"] = (end == L)
                out = model(
                    input_ids=input_ids[:, start:end],
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                if is_last_chunk["flag"]:
                    last_logits = out.logits[0, -1].detach().cpu().float().numpy()
        del past_kv

        for hk in hooks:
            hk.remove()
        if device.type == "mps":
            torch.mps.empty_cache()

        # Precompute exact RoPE cos/sin for positions 0..L-1 in float64
        pos = np.arange(L, dtype=np.float64)
        freqs = np.outer(pos, inv_freq)  # [L, d/2]
        emb = np.concatenate([freqs, freqs], axis=-1)  # [L, d]
        cos_all = np.cos(emb)
        sin_all = np.sin(emb)

        # Cold token range: [S_sink, L - W_win) truncated to exact multiple of B_blk=32
        cold_start = S_sink
        cold_end_raw = L - W_win
        n_cold_blocks = (cold_end_raw - cold_start) // B_blk
        cold_end = cold_start + n_cold_blocks * B_blk
        # Local active tokens = sinks [0, S_sink) + residual + recent window [cold_end, L)
        local_idx = np.concatenate([np.arange(0, cold_start), np.arange(cold_end, L)])

        needle_blk: int | None = None
        if pr["needle_pos_range"] is not None:
            n_mid = (pr["needle_pos_range"][0] + pr["needle_pos_range"][1]) // 2
            if cold_start <= n_mid < cold_end:
                needle_blk = (n_mid - cold_start) // B_blk

        top16_toks = np.argsort(-last_logits)[:16]
        k_pred = int(top16_toks[0])
        runner_up_toks = top16_toks[1:]
        print(
            f"  Prefill done in {time.perf_counter() - t_pr:.2f}s | cold_blocks={n_cold_blocks} "
            f"| needle_blk={needle_blk} | top1='{tok.decode([k_pred])}' (gap={last_logits[k_pred] - last_logits[runner_up_toks[0]]:.2f})"
        )

        # Layer-by-layer analysis
        layer_stats: list[dict[str, Any]] = []
        final_layer_cert: dict[str, Any] = {}

        for l_idx in range(n_layers):
            attn_mod = model.model.layers[l_idx].self_attn
            q_last = captured_q_last.pop(l_idx).view(n_q, d).numpy().astype(np.float64)
            k_pre = torch.cat(captured_k_chunks.pop(l_idx), dim=0).view(L, n_kv, d).permute(1, 0, 2).float().numpy().astype(np.float64)
            v_all = torch.cat(captured_v_chunks.pop(l_idx), dim=0).view(L, n_kv, d).permute(1, 0, 2).float().numpy().astype(np.float64)
            W_o = attn_mod.o_proj.weight.detach().cpu().float().numpy().astype(np.float64)  # [d_model, d_model]

            # Apply exact RoPE in float64
            cos_i = cos_all[L - 1]
            sin_i = sin_all[L - 1]
            q_rot = np.concatenate([-q_last[:, d // 2 :], q_last[:, : d // 2]], axis=-1)
            Q_all = (q_last * cos_i[None, :] + q_rot * sin_i[None, :]) / math.sqrt(d)  # [n_q, d]

            k_rot = np.concatenate([-k_pre[:, :, d // 2 :], k_pre[:, :, : d // 2]], axis=-1)
            K_post = k_pre * cos_all[None, :, :] + k_rot * sin_all[None, :, :]  # [n_kv, L, d]

            # Compute exact full-history attention y_true [n_q, d] and per-block true mass
            y_true = np.zeros((n_q, d), dtype=np.float64)
            y_local = np.zeros((n_q, d), dtype=np.float64)
            Z_local_log = np.zeros(n_q, dtype=np.float64)
            true_blk_max_logit = np.zeros((n_q, n_cold_blocks), dtype=np.float64)
            true_blk_logZ = np.zeros((n_q, n_cold_blocks), dtype=np.float64)

            for h in range(n_q):
                g = h // gqa_rep
                logits_all = K_post[g] @ Q_all[h]  # [L]
                m_all = float(logits_all.max())
                w_all = np.exp(logits_all - m_all)
                y_true[h] = (w_all @ v_all[g]) / w_all.sum()

                logits_loc = logits_all[local_idx]
                m_loc = float(logits_loc.max())
                w_loc = np.exp(logits_loc - m_loc)
                Z_local_log[h] = m_loc + math.log(float(w_loc.sum()))
                y_local[h] = (w_loc @ v_all[g, local_idx]) / w_loc.sum()

                blk_logits = logits_all[cold_start:cold_end].reshape(n_cold_blocks, B_blk)
                true_blk_max_logit[h] = blk_logits.max(axis=1)
                bm = blk_logits.max(axis=1, keepdims=True)
                true_blk_logZ[h] = bm[:, 0] + np.log(np.sum(np.exp(blk_logits - bm), axis=1))

            # True layer attention output o_true = sum_h W_h y_true_h
            o_true = W_o @ y_true.reshape(-1)
            o_true_norm = float(np.linalg.norm(o_true))

            # Select realistic top-k unfolded blocks (by max true-mass / oracle top-k across Q-heads,
            # giving the BEST POSSIBLE active set so we measure the true tightness ceiling of Bands 6 & 8!)
            # Also record Band-6 needle rank independently below.
            blk_mass_score = np.max(true_blk_logZ - Z_local_log[:, None], axis=0)  # [n_cold_blocks]
            unfolded_blks = np.sort(np.argsort(-blk_mass_score)[:k_unfold])
            unfolded_mask = np.zeros(n_cold_blocks, dtype=bool)
            unfolded_mask[unfolded_blks] = True
            rem_blks = np.where(~unfolded_mask)[0]

            # Build active-set exact attention (sinks + window + top-k unfolded blocks)
            unfolded_tok_idx = np.concatenate(
                [np.arange(cold_start + b * B_blk, cold_start + (b + 1) * B_blk) for b in unfolded_blks]
            )
            act_idx = np.concatenate([local_idx, unfolded_tok_idx])

            y_act = np.zeros((n_q, d), dtype=np.float64)
            Z_act_log = np.zeros(n_q, dtype=np.float64)
            for h in range(n_q):
                g = h // gqa_rep
                logits_a = K_post[g, act_idx] @ Q_all[h]
                m_a = float(logits_a.max())
                w_a = np.exp(logits_a - m_a)
                Z_act_log[h] = m_a + math.log(float(w_a.sum()))
                y_act[h] = (w_a @ v_all[g, act_idx]) / w_a.sum()

            o_act = W_o @ y_act.reshape(-1)
            true_rel_err_k8 = float(np.linalg.norm(o_true - o_act) / max(o_true_norm, 1e-12))

            # Also compute REAL KIVI-3 active perturbation on the unfolded blocks!
            k_u_tensor = torch.from_numpy(k_pre[:, unfolded_tok_idx, :]).float().unsqueeze(0)  # [1, n_kv, n_u, d]
            v_u_tensor = torch.from_numpy(v_all[:, unfolded_tok_idx, :]).float().unsqueeze(0)
            packed_u = pack_kivi_groupwise(k_u_tensor, v_u_tensor, n_bits=3, group_size=64, offload_to_cpu=True)
            k_u_hat_t, v_u_hat_t = unpack_kivi_groupwise(packed_u, device="cpu", dtype=torch.float64)
            k_u_hat_pre = k_u_hat_t[0].numpy()  # [n_kv, n_u, d]
            v_u_hat = v_u_hat_t[0].numpy()

            kivi_r_act = np.zeros(n_q, dtype=np.float64)
            kivi_tanh_term = np.zeros(n_q, dtype=np.float64)
            kivi_v_term = np.zeros(n_q, dtype=np.float64)
            kivi_delta_span = np.zeros(n_q, dtype=np.float64)
            kivi_logZ_minus = np.zeros(n_q, dtype=np.float64)
            kivi_logZ_plus = np.zeros(n_q, dtype=np.float64)
            kivi_c_act = np.zeros((n_q, d), dtype=np.float64)
            for h in range(n_q):
                g = h // gqa_rep
                ka = _kivi3_active_perturbation(
                    q_h=q_last[h],
                    Q_h=Q_all[h],
                    K_unfolded_pre=k_pre[g, unfolded_tok_idx],
                    K_unfolded_post=K_post[g, unfolded_tok_idx],
                    V_unfolded=v_all[g, unfolded_tok_idx],
                    K_local_post=K_post[g, local_idx],
                    V_local=v_all[g, local_idx],
                    cos_u=cos_all[unfolded_tok_idx],
                    sin_u=sin_all[unfolded_tok_idx],
                    head_kv_k_hat_pre=k_u_hat_pre[g],
                    head_kv_v_hat=v_u_hat[g],
                )
                kivi_r_act[h] = ka["r_act"]
                kivi_tanh_term[h] = ka["tanh_term"]
                kivi_v_term[h] = ka["v_quant_term"]
                kivi_delta_span[h] = ka["delta_span"]
                kivi_logZ_minus[h] = ka["log_Z_minus"]
                kivi_logZ_plus[h] = ka["log_Z_plus"]
                kivi_c_act[h] = ka["c_act"]

            # Test directions for Band 8 support function:
            # 16 random unit directions + true error direction (if nonzero)
            err_vec = o_true - o_act
            err_norm = float(np.linalg.norm(err_vec))
            if err_norm > 1e-12:
                P_test = np.vstack([P_rand, (err_vec / err_norm)[None, :]])
            else:
                P_test = P_rand

            # On final layer, also build effective linear lm_head difference directions w_j - w_k
            if l_idx == n_layers - 1:
                h_final = final_layer_state["layer_out_last"].numpy().astype(np.float64)
                rms = math.sqrt(float(np.mean(h_final * h_final)) + rms_eps)
                # Linearized LM head weights acting on o_27 perturbation (holding RMS scale & MLP fixed):
                # logit_j(o') = (W_lm[j] * final_norm_w / rms)^T (base + o')
                scale_vec = final_norm_w / rms  # [d_model]
                W_lm_top = (W_lm[top16_toks].astype(np.float64)) * scale_vec[None, :]  # [16, d_model]
                P_lm_diff = W_lm_top[1:] - W_lm_top[0:1]  # [15, d_model] = w_j - w_k
                # Base residual excluding o_true: h_base = h_final - o_true
                h_base = h_final - o_true
                beta_diff = P_lm_diff @ h_base  # [15]
                # Exact logit gap for reference: (w_j - w_k)^T h_final = P_lm_diff @ o_true + beta_diff < 0
                true_lm_margins = P_lm_diff @ o_true + beta_diff
                act_lm_margins = P_lm_diff @ o_act + beta_diff

            var_results: dict[str, Any] = {}
            for v_name, sub_B, ir_m, per_pair_uv in variant_specs:
                # Partition the REMAINING (unretrieved) cold blocks into sub-blocks of width sub_B
                sub_per_blk = B_blk // sub_B
                rem_tok_idx = np.concatenate(
                    [np.arange(cold_start + b * B_blk, cold_start + (b + 1) * B_blk) for b in rem_blks]
                )
                n_sub_rem = len(rem_tok_idx) // sub_B

                # Also compute needle ranking on ALL cold blocks (for B=32 variants)
                needle_rank_ub: int | None = None
                needle_rank_true: int | None = None
                if needle_blk is not None and sub_B == 32:
                    all_ub_scores = np.full(n_cold_blocks, -math.inf, dtype=np.float64)
                    all_true_scores = np.full(n_cold_blocks, -math.inf, dtype=np.float64)
                    for h in range(n_q):
                        g = h // gqa_rep
                        K_all_cold = K_post[g, cold_start:cold_end].reshape(n_cold_blocks, 32, d)
                        V_all_cold = v_all[g, cold_start:cold_end].reshape(n_cold_blocks, 32, d)
                        env_all = _compute_cold_block_envelopes(Q_all[h], K_all_cold, V_all_cold, ir_m, per_pair_uv)
                        # Compare against head's active baseline
                        all_ub_scores = np.maximum(all_ub_scores, env_all["a_plus"] - Z_local_log[h])
                        all_true_scores = np.maximum(all_true_scores, env_all["true_max"] - Z_local_log[h])
                    needle_rank_ub = int(np.sum(all_ub_scores > all_ub_scores[needle_blk])) + 1
                    needle_rank_true = int(np.sum(all_true_scores > all_true_scores[needle_blk])) + 1

                head_ir_slacks = []
                head_uv_slacks = []
                head_tot_slacks = []
                head_excess_max = []
                head_rho_leak_exact = []
                head_rho_leak_kivi = []
                head_frac_prunable_1e2 = []
                head_frac_prunable_1e3 = []

                sigma_O_exact = np.zeros(P_test.shape[0], dtype=np.float64)
                sigma_O_kivi = np.zeros(P_test.shape[0], dtype=np.float64)
                if l_idx == n_layers - 1:
                    sigma_O_lm_exact = np.zeros(P_lm_diff.shape[0], dtype=np.float64)
                    sigma_O_lm_kivi = np.zeros(P_lm_diff.shape[0], dtype=np.float64)

                t_sf = time.perf_counter()
                for h in range(n_q):
                    g = h // gqa_rep
                    K_rem = K_post[g, rem_tok_idx].reshape(n_sub_rem, sub_B, d)
                    V_rem = v_all[g, rem_tok_idx].reshape(n_sub_rem, sub_B, d)
                    env = _compute_cold_block_envelopes(Q_all[h], K_rem, V_rem, ir_m, per_pair_uv)

                    # Soundness assertion: a_minus <= true_min and true_max <= a_plus
                    viol_hi = float(np.max(env["true_max"] - env["a_plus"]))
                    viol_lo = float(np.max(env["a_minus"] - env["true_min"]))
                    soundness_checks["token_logit_bound_checked"] += n_sub_rem * sub_B
                    if viol_hi > 1e-9 or viol_lo > 1e-9:
                        soundness_checks["token_logit_bound_violations"] += 1
                        soundness_checks["max_soundness_margin_violation"] = max(
                            soundness_checks["max_soundness_margin_violation"], viol_hi, viol_lo
                        )

                    head_ir_slacks.append(float(np.median(env["ir_slack"])))
                    head_uv_slacks.append(float(np.median(env["uv_slack"])))
                    head_tot_slacks.append(float(np.median(env["total_slack"])))
                    head_excess_max.append(float(np.median(env["a_plus"] - env["true_max"])))

                    # Log partition bounds for cold sub-blocks: log Z_b^pm = log(sub_B) + a_b^pm
                    log_L_b = math.log(sub_B) + env["a_minus"]
                    log_U_b = math.log(sub_B) + env["a_plus"]

                    # Verify true Z_b in [L_b, U_b]
                    bm = env["true_logits"].max(axis=1, keepdims=True)
                    log_Z_b_true = bm[:, 0] + np.log(np.sum(np.exp(env["true_logits"] - bm), axis=1))
                    soundness_checks["partition_bound_checked"] += n_sub_rem
                    if float(np.max(log_Z_b_true - log_U_b)) > 1e-9 or float(np.max(log_L_b - log_Z_b_true)) > 1e-9:
                        soundness_checks["partition_bound_violations"] += 1

                    # Certified cold-block mass-leakage ceiling (exact active vs kivi active)
                    log_sum_U_b = _logsumexp(log_U_b)
                    # rho_leak = sum(U_b) / (L_A + sum(U_b)) = sigmoid(log_sum_U_b - log_L_A)
                    diff_exact = log_sum_U_b - Z_act_log[h]
                    rho_exact = 1.0 / (1.0 + math.exp(-diff_exact)) if diff_exact > -700 else 0.0
                    head_rho_leak_exact.append(rho_exact)

                    diff_kivi = log_sum_U_b - kivi_logZ_minus[h]
                    rho_kivi = 1.0 / (1.0 + math.exp(-diff_kivi)) if diff_kivi > -700 else 0.0
                    head_rho_leak_kivi.append(rho_kivi)

                    # Per-sub-block prunability: U_b / (L_A + U_b) < 1e-2 (diff < -4.595) or 1e-3 (diff < -6.907)
                    indiv_diff = log_U_b - Z_act_log[h]
                    head_frac_prunable_1e2.append(float(np.mean(indiv_diff < math.log(0.01 / 0.99))))
                    head_frac_prunable_1e3.append(float(np.mean(indiv_diff < math.log(0.001 / 0.999))))

                    # Normalize masses safely by subtracting max log_U across J = {A} U B
                    # (scale invariance of linear-fractional ratio sum(m x)/sum(m)!)
                    W_h = W_o[:, h * d : (h + 1) * d]  # [d_model, d]
                    P_h = P_test @ W_h  # [M, d]

                    # 1. Exact-active mode
                    log_L_J = np.concatenate([[Z_act_log[h]], log_L_b])
                    log_U_J = np.concatenate([[Z_act_log[h]], log_U_b])
                    shift = float(log_U_J.max())
                    L_J = np.exp(np.maximum(log_L_J - shift, -700.0))
                    U_J = np.exp(np.maximum(log_U_J - shift, -700.0))
                    c_J = np.vstack([y_act[h : h + 1], env["c_b"]])
                    r_J = np.concatenate([[0.0], env["r_b"]])
                    sigma_O_exact += _sigma_y_exact_batch(c_J, r_J, L_J, U_J, P_h)

                    # 2. KIVI-3 active mode
                    log_L_Jk = np.concatenate([[kivi_logZ_minus[h]], log_L_b])
                    log_U_Jk = np.concatenate([[kivi_logZ_plus[h]], log_U_b])
                    shift_k = float(log_U_Jk.max())
                    L_Jk = np.exp(np.maximum(log_L_Jk - shift_k, -700.0))
                    U_Jk = np.exp(np.maximum(log_U_Jk - shift_k, -700.0))
                    c_Jk = np.vstack([kivi_c_act[h : h + 1], env["c_b"]])
                    r_Jk = np.concatenate([[kivi_r_act[h]], env["r_b"]])
                    sigma_O_kivi += _sigma_y_exact_batch(c_Jk, r_Jk, L_Jk, U_Jk, P_h)

                    if l_idx == n_layers - 1:
                        P_lm_h = P_lm_diff @ W_h  # [15, d]
                        sigma_O_lm_exact += _sigma_y_exact_batch(c_J, r_J, L_J, U_J, P_lm_h)
                        sigma_O_lm_kivi += _sigma_y_exact_batch(c_Jk, r_Jk, L_Jk, U_Jk, P_lm_h)

                if v_name == "band6_exact_b32":
                    sf_timing_ms[str(L)].append((time.perf_counter() - t_sf) * 1000.0)

                # Soundness check: p^T o_true <= sigma_O_exact(p) AND <= sigma_O_kivi(p)
                proj_true = P_test @ o_true
                viol_sf_ex = float(np.max(proj_true - sigma_O_exact))
                viol_sf_kv = float(np.max(proj_true - sigma_O_kivi))
                soundness_checks["support_func_checked"] += 2 * P_test.shape[0]
                if viol_sf_ex > 1e-6 or viol_sf_kv > 1e-6:
                    soundness_checks["support_func_violations"] += 1
                    soundness_checks["max_soundness_margin_violation"] = max(
                        soundness_checks["max_soundness_margin_violation"], viol_sf_ex, viol_sf_kv
                    )

                # Certified directional upper bound on ||o - o_act|| / ||o|| along probed directions
                proj_act = P_test @ o_act
                cert_dir_err_exact = float(np.max(sigma_O_exact - proj_act) / max(o_true_norm, 1e-12))
                cert_dir_err_kivi = float(np.max(sigma_O_kivi - proj_act) / max(o_true_norm, 1e-12))

                # Band 8 exact 10% relative-error check on probed directions:
                # 99 * sigma_O(p) - 100 * p^T o_act <= 10 * ||o_act||
                o_act_norm = float(np.linalg.norm(o_act))
                rel10_lhs_exact = float(np.max(99.0 * sigma_O_exact - 100.0 * proj_act))
                rel10_pass_exact = bool(rel10_lhs_exact <= 10.0 * o_act_norm)

                var_results[v_name] = {
                    "median_ir_slack": float(np.median(head_ir_slacks)),
                    "median_uv_slack": float(np.median(head_uv_slacks)),
                    "median_total_slack": float(np.median(head_tot_slacks)),
                    "median_excess_over_true_max": float(np.median(head_excess_max)),
                    "mean_rho_leak_exact": float(np.mean(head_rho_leak_exact)),
                    "median_rho_leak_exact": float(np.median(head_rho_leak_exact)),
                    "min_rho_leak_exact": float(np.min(head_rho_leak_exact)),
                    "n_heads_rho_leak_lt_10pct": int(np.sum(np.array(head_rho_leak_exact) < 0.10)),
                    "n_heads_rho_leak_lt_50pct": int(np.sum(np.array(head_rho_leak_exact) < 0.50)),
                    "mean_rho_leak_kivi": float(np.mean(head_rho_leak_kivi)),
                    "frac_blocks_prunable_1e2": float(np.mean(head_frac_prunable_1e2)),
                    "frac_blocks_prunable_1e3": float(np.mean(head_frac_prunable_1e3)),
                    "cert_dir_rel_err_exact": cert_dir_err_exact,
                    "cert_dir_rel_err_kivi": cert_dir_err_kivi,
                    "rel10_pass_probed_dirs_exact": rel10_pass_exact,
                    "needle_rank_ub": needle_rank_ub,
                    "needle_rank_true": needle_rank_true,
                }

                if l_idx == n_layers - 1:
                    cert_margins_exact = sigma_O_lm_exact + beta_diff
                    cert_margins_kivi = sigma_O_lm_kivi + beta_diff
                    final_layer_cert[v_name] = {
                        "true_max_margin": float(np.max(true_lm_margins)),
                        "act_max_margin": float(np.max(act_lm_margins)),
                        "cert_max_margin_exact": float(np.max(cert_margins_exact)),
                        "cert_max_margin_kivi": float(np.max(cert_margins_kivi)),
                        "argmax_certified_exact": bool(np.max(cert_margins_exact) < 0.0),
                        "argmax_certified_kivi": bool(np.max(cert_margins_kivi) < 0.0),
                        "n_runners_up_eliminated_exact": int(np.sum(cert_margins_exact < 0.0)),
                        "n_runners_up_eliminated_kivi": int(np.sum(cert_margins_kivi < 0.0)),
                    }

            layer_stats.append({
                "layer": l_idx,
                "o_true_norm": o_true_norm,
                "true_rel_err_k8": true_rel_err_k8,
                "kivi3_mean_r_act": float(np.mean(kivi_r_act)),
                "kivi3_mean_tanh_term": float(np.mean(kivi_tanh_term)),
                "kivi3_mean_v_quant_term": float(np.mean(kivi_v_term)),
                "kivi3_mean_delta_span": float(np.mean(kivi_delta_span)),
                "variants": var_results,
            })

        # Print concise per-prompt summary
        print(f"  True L0..L27 median rel_err (k={k_unfold}): {np.median([ls['true_rel_err_k8'] for ls in layer_stats]):.4f}")
        for v_name, _, _, _ in variant_specs:
            ir_s = np.median([ls["variants"][v_name]["median_ir_slack"] for ls in layer_stats])
            uv_s = np.median([ls["variants"][v_name]["median_uv_slack"] for ls in layer_stats])
            leak = np.mean([ls["variants"][v_name]["mean_rho_leak_exact"] for ls in layer_stats])
            p1e2 = np.mean([ls["variants"][v_name]["frac_blocks_prunable_1e2"] for ls in layer_stats])
            n_r10 = sum(1 for ls in layer_stats if ls["variants"][v_name]["rel10_pass_probed_dirs_exact"])
            fc = final_layer_cert[v_name]
            print(
                f"  [{v_name:18s}] med_IR_slack={ir_s:5.2f} med_UV_slack={uv_s:5.2f} | "
                f"mean_rho_leak={leak:.3f} prun<1%={100*p1e2:4.1f}% | "
                f"L_rel10={n_r10:2d}/28 | L27_cert={fc['argmax_certified_exact']} "
                f"(true_m={fc['true_max_margin']:+.2f}, cert_m={fc['cert_max_margin_exact']:+.2f}, elim={fc['n_runners_up_eliminated_exact']}/15)"
            )

        prompt_results.append({
            "name": pr["name"],
            "kind": pr["kind"],
            "length": L,
            "n_cold_blocks": n_cold_blocks,
            "needle_blk": needle_blk,
            "top1_token": tok.decode([k_pred]),
            "top1_logit_gap": float(last_logits[k_pred] - last_logits[runner_up_toks[0]]),
            "layers": layer_stats,
            "final_layer_cert": final_layer_cert,
        })
        gc.collect()

    summary = {
        "model": args.model,
        "device": str(device),
        "n_layers": n_layers,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv,
        "head_dim": d,
        "sinks": S_sink,
        "window": W_win,
        "block_size": B_blk,
        "top_k_unfolded": k_unfold,
        "ir_dims_b32": int(ir_mask_32.sum()) * 2,
        "ir_dims_sub8": int(ir_mask_8.sum()) * 2,
        "soundness_checks": soundness_checks,
        "mean_band8_layer_ms_b32": {k: float(np.mean(v)) for k, v in sf_timing_ms.items() if v},
        "prompts": prompt_results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(summary, indent=2)
    out_path.write_text(raw)
    sha = hashlib.sha256(raw.encode()).hexdigest()
    print(f"\nSoundness: {soundness_checks}")
    print(f"Saved receipt: {out_path} (sha256={sha})")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--lengths", default="4096,16384")
    p.add_argument("--sinks", type=int, default=4)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--output", default="results/probe_band6_band8_qwen25_1p5b_mps.json")
    args = p.parse_args()
    run_probe(args)


if __name__ == "__main__":
    main()
