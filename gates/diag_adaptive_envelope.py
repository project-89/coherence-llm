"""Validation of Depth-Adaptive Clean Pre-RoPE IR Envelope + Centroid + Zero-Cost Seam Halo.

Tests the exact geometric hypothesis uncovered by `diag_multikey_seam.py`:
  - Upper semantic layers (l >= cutoff) already achieve ~95-100% target block recall using a tiny
    54 B/head/blk 4-bit clean pre-RoPE IR centroid.
  - Early lexical entity-matching layers (l < cutoff) suffer 32x single-token peak dilution under
    block averaging when 8 decoy templates differ by a single keyword.
  - Storing a Clean Pre-RoPE IR Bounding Envelope (min/max over slow IR dims rotated to uniform
    block mean_pos, zero UV dims, quantized cleanly to 8-bit or 4-bit floor/ceil) in ONLY the
    early lexical layers + keeping 4-bit IR centroid in upper layers + zero-index-cost +-8 seam
    halo eliminates single-word dilution while staying ~3.9-7.0x smaller than FP16 Quest AND
    preserving position-free pre-RoPE re-basing compatibility!

Evaluates across BOTH a non-QK-Norm GQA model (Qwen/Qwen2.5-7B) and a QK-Norm MHA model
(allenai/OLMo-2-1124-7B) on identical n=8 RULER NIAH-MultiKey (8 decoy keys) trials.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from gates.diag_multikey_seam import (
    _fallback_filler_text,
    _load_model,
    _pick_device,
    build_multikey_trials_exact_rng,
)
from coherence_llm.memory.hooks import _apply_norm_tensor
from coherence_llm.memory.quant import (
    pack_kivi_groupwise,
    quantize_4bit_clean,
    quantize_nbit_clean,
    unpack_kivi_groupwise,
)
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import compute_rope_ir_mask, extract_inv_freq, get_attention_module, get_transformer_layers


def _dedup_halo_gather(
    k_arch_flat: torch.Tensor,  # [1, n_kv, n_arch, d_h]
    v_arch_flat: torch.Tensor,
    top_idx: torch.Tensor,      # [1, n_kv, L_cur, k_eff]
    *,
    block_size: int,
    halo: int,
    n_arch: int,
    q_lab: torch.Tensor,        # [1, n_q, L_cur, d_h]
    n_groups: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather selected blocks with +-halo boundary expansion, deduplicated in ascending order."""
    n_kv = k_arch_flat.shape[1]
    L_cur = top_idx.shape[2]
    k_eff = top_idx.shape[3]
    span = block_size + 2 * halo
    dev = k_arch_flat.device

    offsets = torch.arange(-halo, block_size + halo, device=dev, dtype=torch.long)  # [span]
    # [n_kv, L_cur, k_eff, span]
    pos = top_idx[0].unsqueeze(-1) * block_size + offsets.view(1, 1, 1, span)
    valid = (pos >= 0) & (pos < n_arch)
    pos_flat = pos.reshape(n_kv, L_cur, k_eff * span)
    valid_flat = valid.reshape(n_kv, L_cur, k_eff * span)
    # Sort ascending; push invalid slots to the end using sentinel n_arch + 1
    sort_key = torch.where(valid_flat, pos_flat, torch.full_like(pos_flat, n_arch + 1))
    sorted_pos, _ = torch.sort(sort_key, dim=-1)
    is_valid = sorted_pos < n_arch
    is_dup = torch.zeros_like(is_valid)
    is_dup[..., 1:] = (sorted_pos[..., 1:] == sorted_pos[..., :-1]) & is_valid[..., 1:]
    keep = is_valid & (~is_dup)

    safe_pos = sorted_pos.clamp(0, n_arch - 1)  # [n_kv, L_cur, U]
    h_idx = torch.arange(n_kv, device=dev).view(n_kv, 1, 1)
    k_u = k_arch_flat[0][h_idx, safe_pos].unsqueeze(0)  # [1, n_kv, L_cur, U, d_h]
    v_u = v_arch_flat[0][h_idx, safe_pos].unsqueeze(0)
    keep_exp = keep.unsqueeze(0).repeat_interleave(n_groups, dim=1) if n_groups > 1 else keep.unsqueeze(0)
    k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
    v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u

    sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling
    sc_u = sc_u.masked_fill(~keep_exp, -1e9)
    return sc_u, v_u_exp, keep


def evaluate_model(
    model_id: str,
    corpus_text: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_trials: int = 8,
    hist_len: int = 4096,
    window_size: int = 256,
    sink_tokens: int = 4,
    block_size: int = 32,
    k_unfold: int = 8,
    cold_bits: int = 3,
    halo: int = 8,
) -> dict[str, Any]:
    print(f"\n=== Depth-Adaptive Pre-RoPE IR Envelope Audit: {model_id} (n={n_trials}, k={k_unfold}, halo=+-{halo}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = _load_model(model_id, device, dtype)
    trials = build_multikey_trials_exact_rng(
        tok, corpus_text,
        hist_len=hist_len, window_size=window_size, sink_tokens=sink_tokens,
        block_size=block_size, n_trials=n_trials, seed=2026,
    )

    layers = get_transformer_layers(model)
    n_layers = len(layers)
    cfg = model.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    n_groups = n_q // n_kv
    d_h = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
    inv_freq = extract_inv_freq(model).to(device=device, dtype=torch.float32)
    ir_mask = compute_rope_ir_mask(inv_freq, d_h, block_size=block_size).to(device=device)
    n_ir = int(ir_mask.sum().item())

    third_cut = math.ceil(n_layers / 3)
    half_cut = n_layers // 2

    # Exact index bytes per head-block
    b_centroid_4b = (n_ir + 1) // 2 + 4
    b_env_4b = 2 * ((n_ir + 1) // 2 + 4)
    b_env_8b = 2 * (n_ir + 4)
    b_quest_fp16 = d_h * 4

    def _avg_bytes(cut: int, b_early: int) -> float:
        return round((cut * b_early + (n_layers - cut) * b_centroid_4b) / n_layers, 2)

    arm_specs = [
        ("exact_full_kv", "exact", 0, 0, 0),
        ("window_only_k0", "window", 0, 0, 0),
        ("quest_fp16_k8", "quest_fp16", 0, 0, 0),
        ("ir_centroid_4bit_k8", "centroid4", 0, 0, 0),
        ("ir_adaptive_q4_third_halo", "adaptive", third_cut, 4, halo),
        ("ir_adaptive_q8_third_halo", "adaptive", third_cut, 8, halo),
        ("ir_adaptive_q8_half_halo", "adaptive", half_cut, 8, halo),
    ]

    meta_bytes = {
        "quest_fp16_k8": float(b_quest_fp16),
        "ir_centroid_4bit_k8": float(b_centroid_4b),
        "ir_adaptive_q4_third_halo": _avg_bytes(third_cut, b_env_4b),
        "ir_adaptive_q8_third_halo": _avg_bytes(third_cut, b_env_8b),
        "ir_adaptive_q8_half_halo": _avg_bytes(half_cut, b_env_8b),
    }

    arm_hits: dict[str, list[int]] = {name: [] for name, *_ in arm_specs}
    arm_outputs: dict[str, list[str]] = {name: [] for name, *_ in arm_specs}

    for tr in trials:
        hist_ids = torch.tensor([tr["hist_ids"]], device=device, dtype=torch.long)
        q_ids = torch.tensor([tr["q_ids"]], device=device, dtype=torch.long)
        L_hist = hist_ids.shape[1]
        L_q = q_ids.shape[1]
        target_val = tr["target_val"]

        with torch.inference_mode():
            out_h = model(input_ids=hist_ids, use_cache=True)
            pkv = out_h.past_key_values
            hist_k = [pkv.layers[l].keys[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            hist_v = [pkv.layers[l].values[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
            del out_h, pkv

            n_arch = ((L_hist - sink_tokens - window_size) // block_size) * block_size
            arch_end = sink_tokens + n_arch
            win_start = arch_end
            n_blk = n_arch // block_size

            pos_arch = torch.arange(sink_tokens, arch_end, device=device, dtype=torch.float32)
            cos_a, sin_a = rope_cos_sin(inv_freq, pos_arch)
            cos_a = cos_a.view(1, 1, n_arch, d_h)
            sin_a = sin_a.view(1, 1, n_arch, d_h)
            mean_pos = pos_arch.view(n_blk, block_size).mean(dim=1)
            cos_b, sin_b = rope_cos_sin(inv_freq, mean_pos)
            cos_b = cos_b.view(1, 1, n_blk, d_h)
            sin_b = sin_b.view(1, 1, n_blk, d_h)

            layer_state: list[dict[str, Any]] = []
            for l in range(n_layers):
                k_all, v_all = hist_k[l], hist_v[l]
                k_sw = torch.cat([k_all[:, :, :sink_tokens, :], k_all[:, :, win_start:, :]], dim=2)
                v_sw = torch.cat([v_all[:, :, :sink_tokens, :], v_all[:, :, win_start:, :]], dim=2)
                k_arch = k_all[:, :, sink_tokens:arch_end, :]
                v_arch = v_all[:, :, sink_tokens:arch_end, :]

                packed = pack_kivi_groupwise(k_arch, v_arch, n_bits=cold_bits, group_size=64, offload_to_cpu=False)
                k_cold_flat, v_cold_flat = unpack_kivi_groupwise(packed, device=device, dtype=k_all.dtype)
                k_cold = k_cold_flat.view(1, n_kv, n_blk, block_size, d_h)
                v_cold = v_cold_flat.view(1, n_kv, n_blk, block_size, d_h)

                # Published FP16 Quest (post-RoPE min/max)
                k_lab_blk = k_arch.float().view(1, n_kv, n_blk, block_size, d_h)
                q_min = k_lab_blk.amin(dim=3).to(torch.float16).float()
                q_max = k_lab_blk.amax(dim=3).to(torch.float16).float()

                # Pre-RoPE IR content frame (zero UV dims)
                k_pre = invert_rope(k_arch.float(), cos_a, sin_a).view(1, n_kv, n_blk, block_size, d_h)
                k_pre_ir = torch.where(ir_mask.view(1, 1, 1, 1, d_h), k_pre, torch.zeros_like(k_pre))

                # 4-bit Clean IR Centroid (rotated to block mean_pos)
                norms = k_pre_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                c_pre = (k_pre_ir / norms).mean(dim=3) * norms.mean(dim=3)
                c_lab = apply_rope(c_pre, cos_b, sin_b)
                c_ir_4b = quantize_4bit_clean(c_lab, mask=ir_mask, mode="nearest").float()

                # Pre-RoPE Clean IR Bounding Envelope (rotated uniformly to block mean_pos -> zero within-block RoPE spread, zero UV bloat!)
                st_l: dict[str, Any] = {
                    "k_full": k_all, "v_full": v_all,
                    "k_sw": k_sw, "v_sw": v_sw,
                    "k_cold": k_cold, "v_cold": v_cold,
                    "k_cold_flat": k_cold_flat, "v_cold_flat": v_cold_flat,
                    "q_min": q_min, "q_max": q_max,
                    "c_ir_4b": c_ir_4b,
                }
                if l < half_cut:
                    # Rotate all block tokens to the uniform block mean position (zero UV, zero within-block RoPE smear)
                    k_ir_mp = apply_rope(k_pre_ir, cos_b.unsqueeze(3), sin_b.unsqueeze(3))
                    env_lo = k_ir_mp.amin(dim=3)
                    env_hi = k_ir_mp.amax(dim=3)
                    st_l["env4_min"] = quantize_nbit_clean(env_lo, ir_mask, n_bits=4, mode="floor")
                    st_l["env4_max"] = quantize_nbit_clean(env_hi, ir_mask, n_bits=4, mode="ceil")
                    st_l["env8_min"] = quantize_nbit_clean(env_lo, ir_mask, n_bits=8, mode="floor")
                    st_l["env8_max"] = quantize_nbit_clean(env_hi, ir_mask, n_bits=8, mode="ceil")
                layer_state.append(st_l)

            del hist_k, hist_v

            for arm_name, mode, env_cut, env_bits, arm_halo in arm_specs:
                dyn_k: list[torch.Tensor | None] = [None] * n_layers
                dyn_v: list[torch.Tensor | None] = [None] * n_layers

                def _make_fwd(layer_idx: int, attn_mod: Any, st: dict[str, Any]):
                    scaling = getattr(attn_mod, "scaling", 1.0 / math.sqrt(d_h))

                    def _fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kw):
                        B_sz, L_cur, _ = hidden_states.shape
                        q = attn_mod.q_proj(hidden_states).view(B_sz, L_cur, n_q, d_h).transpose(1, 2)
                        k_new = attn_mod.k_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        v_new = attn_mod.v_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                            q = _apply_norm_tensor(attn_mod.q_norm, q)
                        if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                            k_new = _apply_norm_tensor(attn_mod.k_norm, k_new)

                        if position_embeddings is not None:
                            cos_c, sin_c = position_embeddings
                            cos_c = cos_c.unsqueeze(1).to(dtype=q.dtype)
                            sin_c = sin_c.unsqueeze(1).to(dtype=q.dtype)
                        else:
                            pos_c = cache_position.to(device=device, dtype=torch.float32)
                            cos_c, sin_c = rope_cos_sin(inv_freq, pos_c)
                            cos_c = cos_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)
                            sin_c = sin_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)

                        q_lab = apply_rope(q, cos_c, sin_c)
                        k_lab_new = apply_rope(k_new, cos_c, sin_c)

                        if dyn_k[layer_idx] is None:
                            dyn_k[layer_idx] = k_lab_new
                            dyn_v[layer_idx] = v_new
                        else:
                            dyn_k[layer_idx] = torch.cat([dyn_k[layer_idx], k_lab_new], dim=2)
                            dyn_v[layer_idx] = torch.cat([dyn_v[layer_idx], v_new], dim=2)
                        k_suf = dyn_k[layer_idx]
                        v_suf = dyn_v[layer_idx]
                        assert k_suf is not None and v_suf is not None

                        if mode == "exact":
                            k_cat = torch.cat([st["k_full"], k_suf], dim=2)
                            v_cat = torch.cat([st["v_full"], v_suf], dim=2)
                            k_exp = k_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_cat
                            v_exp = v_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_cat
                            sc = torch.matmul(q_lab.float(), k_exp.float().transpose(-2, -1)) * scaling
                            if L_cur > 1:
                                n_pre = k_cat.shape[2] - L_cur
                                cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                                sc[:, :, :, n_pre:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)
                            probs = F.softmax(sc, dim=-1).to(dtype=v_exp.dtype)
                            out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        k_base = torch.cat([st["k_sw"], k_suf], dim=2)
                        v_base = torch.cat([st["v_sw"], v_suf], dim=2)
                        k_b_exp = k_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_base
                        v_b_exp = v_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_base
                        sc_base = torch.matmul(q_lab.float(), k_b_exp.float().transpose(-2, -1)) * scaling
                        if L_cur > 1:
                            n_pre = k_base.shape[2] - L_cur
                            cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                            sc_base[:, :, :, n_pre:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)

                        if mode == "window":
                            probs = F.softmax(sc_base, dim=-1).to(dtype=v_b_exp.dtype)
                            out = torch.matmul(probs, v_b_exp).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        k_eff = min(k_unfold, n_blk)
                        q_g = q_lab.float().view(B_sz, n_kv, n_groups, L_cur, d_h)
                        if mode == "quest_fp16":
                            qp = F.relu(q_g); qn = q_g - qp
                            sc_blk = (torch.einsum("bhgld,bhnd->bhgln", qp, st["q_max"]) + torch.einsum("bhgld,bhnd->bhgln", qn, st["q_min"])) * scaling
                        elif mode == "adaptive" and layer_idx < env_cut:
                            qp = F.relu(q_g); qn = q_g - qp
                            emx = st["env8_max"] if env_bits == 8 else st["env4_max"]
                            emn = st["env8_min"] if env_bits == 8 else st["env4_min"]
                            sc_blk = (torch.einsum("bhgld,bhnd->bhgln", qp, emx) + torch.einsum("bhgld,bhnd->bhgln", qn, emn)) * scaling
                        else:
                            sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, st["c_ir_4b"]) * scaling

                        top_idx = torch.topk(sc_blk.amax(dim=2), k=k_eff, dim=-1).indices  # [1, n_kv, L_cur, k_eff]
                        if arm_halo > 0:
                            sc_u, v_u_exp, _ = _dedup_halo_gather(
                                st["k_cold_flat"], st["v_cold_flat"], top_idx,
                                block_size=block_size, halo=arm_halo, n_arch=n_arch,
                                q_lab=q_lab, n_groups=n_groups, scaling=scaling,
                            )
                        else:
                            h_idx = torch.arange(n_kv, device=device).view(n_kv, 1, 1)
                            k_u = st["k_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                            v_u = st["v_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                            k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
                            v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u
                            sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling

                        probs = F.softmax(torch.cat([sc_base, sc_u], dim=-1), dim=-1).to(dtype=v_b_exp.dtype)
                        n_b = k_base.shape[2]
                        out_b = torch.matmul(probs[..., :n_b], v_b_exp)
                        out_u = torch.einsum("bhlu,bhlud->bhld", probs[..., n_b:], v_u_exp)
                        out = (out_b + out_u).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                        return attn_mod.o_proj(out), None

                    return _fwd

                orig_fwds = []
                for l in range(n_layers):
                    attn = get_attention_module(layers[l])
                    orig_fwds.append((attn, attn.forward))
                    attn.forward = _make_fwd(l, attn, layer_state[l])

                try:
                    q_pos = torch.arange(L_hist, L_hist + L_q, device=device, dtype=torch.long).unsqueeze(0)
                    out_q = model(input_ids=q_ids, position_ids=q_pos, cache_position=q_pos[0], use_cache=False)
                    next_tok = int(out_q.logits[0, -1].argmax().item())
                    gen_ids = [next_tok]
                    cur_pos = L_hist + L_q
                    eos_id = getattr(tok, "eos_token_id", None)
                    for step_i in range(9):
                        if eos_id is not None and next_tok == eos_id:
                            break
                        if step_i >= 4 and "\n" in tok.decode([next_tok], skip_special_tokens=True):
                            break
                        inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                        p_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                        out_g = model(input_ids=inp, position_ids=p_t, cache_position=p_t[0], use_cache=False)
                        next_tok = int(out_g.logits[0, -1].argmax().item())
                        gen_ids.append(next_tok)
                        cur_pos += 1
                finally:
                    for attn, ofwd in orig_fwds:
                        attn.forward = ofwd

                text = tok.decode(gen_ids, skip_special_tokens=True)
                hit = 1 if target_val in text else 0
                arm_hits[arm_name].append(hit)
                arm_outputs[arm_name].append(text[:48].replace("\n", " "))

            del layer_state
            if device.type == "mps":
                torch.mps.empty_cache()

    res: dict[str, Any] = {
        "model_id": model_id,
        "num_layers": n_layers,
        "early_third_cut": third_cut,
        "early_half_cut": half_cut,
        "ir_dims": f"{n_ir}/{d_h}",
        "arms": {},
    }
    for name, *_ in arm_specs:
        hits = arm_hits[name]
        b = meta_bytes.get(name, 0.0)
        ratio_vs_quest = round(b_quest_fp16 / b, 2) if b > 0 else None
        res["arms"][name] = {
            "hits": sum(hits),
            "n": len(hits),
            "acc": round(sum(hits) / max(1, len(hits)), 4),
            "per_trial_hits": hits,
            "avg_meta_bytes_per_head_block": b,
            "smaller_than_fp16_quest": ratio_vs_quest,
        }
        print(
            f"  {name:28s}: {sum(hits):2d}/{len(hits)} ({100*sum(hits)/len(hits):5.1f}%) | "
            f"meta={b:6.1f} B/blk ({f'{ratio_vs_quest:.2f}x smaller' if ratio_vs_quest else '—'}) | trials={hits}",
            flush=True,
        )

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="Qwen/Qwen2.5-7B,allenai/OLMo-2-1124-7B")
    p.add_argument("--corpus", default="", help="Optional path to real text corpus (e.g. PG-19); falls back to built-in prose if omitted")
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--k-unfold", type=int, default=8)
    p.add_argument("--halo", type=int, default=8)
    p.add_argument("--output", default="results/diag_adaptive_envelope_apple_silicon.json")
    args = p.parse_args()

    device = _pick_device("auto")
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    corpus_text = Path(args.corpus).read_text(errors="ignore") if (args.corpus and Path(args.corpus).exists()) else _fallback_filler_text()

    t0 = time.perf_counter()
    out: dict[str, Any] = {
        "benchmark": "depth_adaptive_prerope_ir_envelope_multikey",
        "device": str(device),
        "dtype": str(dtype),
        "n_trials": args.n_trials,
        "k_unfold": args.k_unfold,
        "halo": args.halo,
        "models": {},
    }
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        out["models"][m] = evaluate_model(
            m, corpus_text, device=device, dtype=dtype,
            n_trials=args.n_trials, k_unfold=args.k_unfold, halo=args.halo,
        )
        out["elapsed_s"] = round(time.perf_counter() - t0, 2)
        Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['elapsed_s']}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
