#!/usr/bin/env python3
"""Diagnostic & v0.6 Pure-Geometry Upgrade Suite for 16K & 131K (4.0x Native) Beyond-Native Context.

Follows Astra & Carbon R1/R2 scientific audit recommendations:
  1. Phase 1 (131K Oracle & Rank Autopsy): Measures exact target-block rank, top-16 / top-48 inclusion
     per layer on Qwen3-1.7B-Base at L=131,072 (4.0x native) on the EXACT PG-19 validation books,
     separating routing recall vs 3-bit precision vs dense L0-1 slow-plane RoPE sign inversion.
  2. Phase 2 (131K Pure-Geometry Upgrade Matrix): Evaluates streaming slow_clamp dense RoPE,
     lossless rebased_fp16 dense layers, Rank-1 causal bath-mean cone suppression (schur_proj /
     unit_centered), layer-synchronized virtual page charts (rebase_sync_heads), decode-step chart
     locking (decode_lock_chart), and fast bulk prefill (prefill_k_unfold=0, keep_inactive_radars=False,
     zero-sort halo, lazy zero-sync telemetry, preallocated dense slab).
  3. Phase 3 (16K 4-Task Calibration & Speed Check): Verifies std-calibrated PR adaptive-k
     (recovering qa_multidoc while preserving 100% niah_multikey) and wall-clock prefill speedup.
  4. Phase 4 (Optional 196K / 262K Frontier Push): If a pure-geometry config clears 2/2 exact at 131K,
     immediately tests 196,608 (6.0x native) and 262,144 (8.0x native).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.memory.fold_cache import FoldKVLayer
from gates.bench_ruler_extended_prod import _model_fwd_logits_last, build_extended_ruler_tasks
from gates.bench_ruler_honest import _fallback_filler_text, _score_recall


def _load_corpus(corpus_path: str, min_chars: int = 2_500_000) -> tuple[str, str, str]:
    """Load real PG-19 book text from file or HuggingFace `deepmind/pg19` / `emozilla/pg19` validation split."""
    if corpus_path:
        p = Path(corpus_path)
        if p.exists():
            raw = p.read_bytes()
            return raw.decode("utf-8", errors="ignore"), str(p), hashlib.sha256(raw).hexdigest()
    # Download real PG-19 validation books via datasets streaming (matching prior Colab PG-19 corpus)
    try:
        from datasets import load_dataset

        for ds_name in ("emozilla/pg19", "deepmind/pg19"):
            try:
                ds = load_dataset(ds_name, split="validation", streaming=True)
                parts: list[str] = []
                total = 0
                for row in ds:
                    txt = str(row.get("text", ""))
                    if len(txt) > 1000:
                        parts.append(txt)
                        total += len(txt)
                    if total >= min_chars:
                        break
                if total >= 500_000:
                    joined = "\n\n".join(parts)
                    raw = joined.encode("utf-8")
                    return joined, f"hf:{ds_name}:validation", hashlib.sha256(raw).hexdigest()
            except Exception:
                continue
    except Exception:
        pass
    fb = _fallback_filler_text() * 60
    raw = fb.encode("utf-8")
    return fb, "synthetic_fallback", hashlib.sha256(raw).hexdigest()


def _gpu_sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _find_needle_blocks(
    hist_ids: list[int],
    answer: str,
    tokenizer: Any,
    *,
    sink_tokens: int,
    block_size: int,
) -> dict[str, Any]:
    """Locate exact token indices and archived cold-block IDs containing the needle answer."""
    # Try multiple leading-space tokenizations of the answer string
    candidates = [
        tokenizer.encode(answer, add_special_tokens=False),
        tokenizer.encode(" " + answer, add_special_tokens=False),
        tokenizer.encode(": " + answer, add_special_tokens=False),
    ]
    found_pos: list[int] = []
    for sub in candidates:
        if not sub:
            continue
        m = len(sub)
        for i in range(len(hist_ids) - m + 1):
            if hist_ids[i : i + m] == sub:
                found_pos.extend(range(i, i + m))
        if found_pos:
            break
    if not found_pos:
        # Fallback: decode around expected ~25% region
        est = max(sink_tokens, int(len(hist_ids) * 0.25))
        found_pos = [est]
    uniq_pos = sorted(set(found_pos))
    blk_ids = sorted(set((p - sink_tokens) // block_size for p in uniq_pos if p >= sink_tokens))
    return {
        "token_positions": uniq_pos,
        "target_block_ids": blk_ids,
        "needle_depth_frac": float(uniq_pos[0]) / max(1, len(hist_ids)),
    }


def _run_prefill_and_eval(
    model: Any,
    tokenizer: Any,
    item: dict[str, Any],
    fcfg: FoldKVConfig,
    *,
    task_name: str = "niah_single",
    device: torch.device,
    prefill_chunk: int = 256,
    oracle_force_blocks: list[int] | None = None,
    record_target_ranks: list[int] | None = None,
) -> dict[str, Any]:
    """Stream history prefill + question prompt + greedy decode with optional oracle injection & rank logging."""
    hist_ids = item["hist_ids"]
    q_ids = item["q_ids"]
    targets = item.get("targets", item.get("answers", []))
    max_new = int(item.get("max_new_tokens", item.get("max_new", 12)))
    trial_idx = int(item.get("idx", item.get("trial", 0)))
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    rank_diag: dict[int, dict[str, Any]] = {}

    with attach_fold_memory(model, config=fcfg) as cache:
        # Optional diagnostic / oracle wrapper around select_blocks_adaptive during question + decode!
        orig_selects: dict[int, Any] = {}
        active_diag_flag = {"mode": "off"}  # "off" | "question" | "decode"

        if oracle_force_blocks is not None or record_target_ranks is not None:
            tgt_set = set(oracle_force_blocks or record_target_ranks or [])

            for li, ly in enumerate(cache.layers):
                assert isinstance(ly, FoldKVLayer)
                if ly.is_dense_override or not ly.is_global:
                    continue
                orig_fn = ly.select_blocks_adaptive
                orig_selects[li] = orig_fn

                def _make_wrap(layer_obj: FoldKVLayer, layer_i: int, base_fn: Any):
                    def _wrapped(
                        q_lab: torch.Tensor,
                        *,
                        q_pre: torch.Tensor | None = None,
                        scaling: float = 1.0,
                        k_unfold: int | None = None,
                        allow_adaptive: bool | None = None,
                    ):
                        tb, bv = base_fn(
                            q_lab, q_pre=q_pre, scaling=scaling, k_unfold=k_unfold, allow_adaptive=allow_adaptive
                        )
                        if active_diag_flag["mode"] == "off" or tb.shape[-1] == 0:
                            return tb, bv

                        # Record the ACTUAL final question token by overwriting across question subchunks
                        # and freezing once mode transitions to "decode" before greedy generation.
                        if record_target_ranks is not None and active_diag_flag["mode"] == "question":
                            # Compute exact rank of target block(s) on the last query token
                            n_b = layer_obj.num_archived_blocks
                            B_b, n_q, L_q, d_h = q_lab.shape
                            dev = q_lab.device
                            n_kv = tb.shape[1]
                            n_g = max(1, n_q // n_kv)
                            q_last_lab = q_lab[:, :, -1:, :]
                            q_last_pre = q_pre[:, :, -1:, :] if q_pre is not None else q_last_lab
                            # Reuse select_blocks_adaptive with k_unfold=n_b? Better: score full blocks via topk(n_b)
                            # by calling base_fn with k_unfold=min(n_b, 128) for top-128 rank check!
                            tb_top = tb[0, :, -1, :]  # [n_kv, k_slice]
                            bv_top = bv[0, :, -1, :] if bv is not None else torch.ones_like(tb_top, dtype=torch.bool)
                            hit_heads = 0
                            for hi in range(n_kv):
                                sel = set(tb_top[hi][bv_top[hi]].tolist())
                                if sel & tgt_set:
                                    hit_heads += 1
                            # Also compute exact full ranking across all n_b blocks for the last query token
                            rad_dt = torch.float16 if dev.type == "cuda" else torch.float32
                            qlg = q_last_lab.to(dtype=rad_dt).reshape(1, n_kv, n_g, 1, d_h)
                            qpg = q_last_pre.to(dtype=rad_dt).reshape(1, n_kv, n_g, 1, d_h)
                            use_env = layer_obj.use_ir_envelope and (
                                (layer_obj.config.rebase_positions and len(layer_obj.radar_box_min_pre) == n_b)
                                or ((not layer_obj.config.rebase_positions) and len(layer_obj.radar_box_min) == n_b)
                            )
                            if use_env:
                                kmin = (layer_obj.radar_box_min_pre if layer_obj.config.rebase_positions else layer_obj.radar_box_min).as_tensor(dev, dtype=rad_dt)
                                kmax = (layer_obj.radar_box_max_pre if layer_obj.config.rebase_positions else layer_obj.radar_box_max).as_tensor(dev, dtype=rad_dt)
                                qu = qpg if layer_obj.config.rebase_positions else qlg
                                qp = F.relu(qu).reshape(1, n_kv, n_g, d_h)
                                qn = qu.reshape(1, n_kv, n_g, d_h) - qp
                                sc = ((torch.matmul(qp, kmax.transpose(-2, -1)) + torch.matmul(qn, kmin.transpose(-2, -1))).float() * scaling).amax(dim=2)[0]
                            else:
                                m_sub = int(layer_obj.config.radar_subblocks)
                                use_sub = m_sub > 1 and (
                                    (layer_obj.config.rebase_positions and len(layer_obj.radar_sub_pre) == n_b * m_sub)
                                    or ((not layer_obj.config.rebase_positions) and len(layer_obj.radar_sub_lab) == n_b * m_sub)
                                )
                                if use_sub:
                                    n_rad = n_b * m_sub
                                    rad = (layer_obj.radar_sub_pre if layer_obj.config.rebase_positions else layer_obj.radar_sub_lab).as_tensor(dev, dtype=rad_dt)
                                    bsum = layer_obj._sub_bath_sum_pre if layer_obj.config.rebase_positions else layer_obj._sub_bath_sum_lab
                                else:
                                    m_sub = 1
                                    n_rad = n_b
                                    rad = (layer_obj.radar_centroids_pre if layer_obj.config.rebase_positions else layer_obj.radar_centroids_lab).as_tensor(dev, dtype=rad_dt)
                                    bsum = layer_obj._bath_sum_pre if layer_obj.config.rebase_positions else layer_obj._bath_sum_lab
                                qf = (qpg if layer_obj.config.rebase_positions else qlg).reshape(1, n_kv, n_g, d_h)
                                if layer_obj.config.radar_center_bath != "none" and bsum is not None:
                                    mu = bsum.to(device=dev, dtype=torch.float32) / float(n_rad)
                                    if layer_obj.config.radar_center_bath == "schur_proj":
                                        mh = F.normalize(mu, dim=-1, eps=1e-6)
                                        rd = torch.matmul(qf, rad.transpose(-2, -1)).float()
                                        qpj = torch.matmul(qf.float(), mh.transpose(-2, -1))
                                        cpj = (rad.float() * mh).sum(dim=-1).unsqueeze(2)
                                        raw_s = (rd - qpj * cpj) * scaling
                                    else:
                                        rc = F.normalize(rad.float() - mu, dim=-1, eps=1e-6).to(dtype=rad_dt)
                                        raw_s = torch.matmul(qf, rc.transpose(-2, -1)).float() * scaling
                                else:
                                    raw_s = torch.matmul(qf, rad.transpose(-2, -1)).float() * scaling
                                if m_sub > 1:
                                    sc = raw_s.reshape(1, n_kv, n_g, n_b, m_sub).amax(dim=(2, 4))[0]
                                else:
                                    sc = raw_s.amax(dim=2)[0]
                            if layer_obj.config.rebase_sync_heads and n_kv > 1:
                                if getattr(layer_obj.config, "rebase_sync_mode", "raw") == "zscore":
                                    fin_h = torch.isfinite(sc)
                                    cnt_h = fin_h.sum(dim=-1, keepdim=True).clamp_min(1).float()
                                    safe_h = torch.where(fin_h, sc, torch.zeros_like(sc))
                                    mean_h = safe_h.sum(dim=-1, keepdim=True) / cnt_h
                                    var_h = (
                                        torch.where(fin_h, (sc - mean_h).pow(2), torch.zeros_like(sc)).sum(dim=-1, keepdim=True)
                                        / cnt_h
                                    )
                                    std_h = var_h.sqrt().clamp_min(1e-6)
                                    z_h = torch.where(fin_h, (sc - mean_h) / std_h, torch.full_like(sc, float("-inf")))
                                    sc = z_h.amax(dim=0, keepdim=True).expand(n_kv, n_b)
                                else:
                                    sc = sc.amax(dim=0, keepdim=True).expand(n_kv, n_b)
                            # Exact rank of best target block per KV head (1-based)
                            best_ranks = []
                            for hi in range(n_kv):
                                row = sc[hi]
                                r_best = n_b
                                for tbid in tgt_set:
                                    if 0 <= tbid < n_b:
                                        r_this = int((row > row[tbid]).sum().item()) + 1
                                        if r_this < r_best:
                                            r_best = r_this
                                best_ranks.append(r_best)
                            rank_diag[layer_i] = {
                                "use_env": bool(use_env),
                                "n_b_at_question_end": int(n_b),
                                "hit_heads_of_nkv": f"{hit_heads}/{n_kv}",
                                "hit_frac": hit_heads / max(1, n_kv),
                                "min_rank": int(min(best_ranks)),
                                "median_rank": int(sorted(best_ranks)[len(best_ranks) // 2]),
                                "max_rank": int(max(best_ranks)),
                                "top16_heads": sum(1 for r in best_ranks if r <= 16),
                                "top48_heads": sum(1 for r in best_ranks if r <= 48),
                            }

                        if oracle_force_blocks:
                            # Inject target block(s) into every (b, h, q) replacing trailing slot(s), preserving sort order!
                            n_b = layer_obj.num_archived_blocks
                            valid_tgts = [b for b in oracle_force_blocks if 0 <= b < n_b]
                            if valid_tgts:
                                tb_mod = tb.clone()
                                bv_mod = bv.clone() if bv is not None else None
                                for ti_idx, tbid in enumerate(valid_tgts):
                                    if ti_idx >= tb_mod.shape[-1]:
                                        break
                                    already = (tb_mod == tbid) if bv_mod is None else ((tb_mod == tbid) & bv_mod)
                                    missing = ~already.any(dim=-1)  # [B, n_kv, L_q]
                                    if bool(missing.any()):
                                        slot = tb_mod.shape[-1] - 1 - ti_idx
                                        tb_mod[..., slot] = torch.where(missing, torch.full_like(tb_mod[..., slot], tbid), tb_mod[..., slot])
                                        if bv_mod is not None:
                                            bv_mod[..., slot] = torch.where(missing, torch.ones_like(bv_mod[..., slot]), bv_mod[..., slot])
                                if layer_obj.config.rebase_positions:
                                    if bv_mod is None:
                                        tb_mod = tb_mod.sort(dim=-1).values
                                    else:
                                        sk = torch.where(bv_mod, tb_mod, torch.full_like(tb_mod, n_b + 1))
                                        sk_s, _ = torch.sort(sk, dim=-1)
                                        bv_mod = sk_s < n_b
                                        tb_mod = sk_s.clamp(0, n_b - 1)
                                return tb_mod, bv_mod
                        return tb, bv

                    return _wrapped

                ly.select_blocks_adaptive = _make_wrap(ly, li, orig_fn)  # type: ignore[method-assign]

        # 1. Stream history prefill inside explicit bulk_prefill() so prefill_k_unfold / adaptive_k_prefill=False
        # apply cleanly to bulk history while the question prompt q_t ALWAYS unfolds full cold memory + adaptive-k!
        _gpu_sync(device)
        t_pre0 = time.perf_counter()
        hist_t = torch.tensor([hist_ids], dtype=torch.long, device=device)
        with torch.inference_mode(), cache.bulk_prefill():
            for c0 in range(0, len(hist_ids), prefill_chunk):
                c1 = min(len(hist_ids), c0 + prefill_chunk)
                pos_c = torch.arange(c0, c1, device=device, dtype=torch.long)
                _model_fwd_logits_last(
                    model,
                    input_ids=hist_t[:, c0:c1],
                    position_ids=pos_c.unsqueeze(0),
                    cache_position=pos_c,
                    past_key_values=cache,
                    use_cache=True,
                )
        _gpu_sync(device)
        prefill_sec = time.perf_counter() - t_pre0

        # 2. Activate diagnostic/oracle strictly for question prompt + decode (OUTSIDE bulk_prefill!)
        active_diag_flag["mode"] = "question"
        _gpu_sync(device)
        t_q0 = time.perf_counter()
        gen_ids: list[int] = []
        with torch.inference_mode():
            q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
            q_pos = torch.arange(len(hist_ids), len(hist_ids) + len(q_ids), device=device, dtype=torch.long)
            out = _model_fwd_logits_last(
                model,
                input_ids=q_t,
                position_ids=q_pos.unsqueeze(0),
                cache_position=q_pos,
                past_key_values=cache,
                use_cache=True,
            )
            next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        _gpu_sync(device)
        ttft_ms = (time.perf_counter() - t_q0) * 1000.0
        gen_ids.append(next_tok)

        # Freeze question-end rank_diag while keeping optional oracle active for decode steps
        active_diag_flag["mode"] = "decode"

        t_dec0 = time.perf_counter()
        cur_pos = len(hist_ids) + len(q_ids)
        with torch.inference_mode():
            for _ in range(max_new - 1):
                if eos_id is not None and next_tok == eos_id:
                    break
                tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                p_t = torch.tensor([cur_pos], device=device, dtype=torch.long)
                out = _model_fwd_logits_last(
                    model,
                    input_ids=tok_t,
                    position_ids=p_t.unsqueeze(0),
                    cache_position=p_t,
                    past_key_values=cache,
                    use_cache=True,
                )
                next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
                gen_ids.append(next_tok)
                cur_pos += 1
        _gpu_sync(device)
        dec_sec = time.perf_counter() - t_dec0

        ms = cache.memory_stats()
        uniq_vals = [
            float(ly.last_unique_unfolded_tokens)
            for ly in cache.layers
            if isinstance(ly, FoldKVLayer) and (not ly.is_dense_override) and ly.is_global
        ]
        mean_uniq = sum(uniq_vals) / max(1, len(uniq_vals))

        # Break closure reference cycles before exiting so GPU VRAM frees immediately between trials
        for li, orig_fn in orig_selects.items():
            cache.layers[li].select_blocks_adaptive = orig_fn  # type: ignore[method-assign]
        orig_selects.clear()

    peak_mib = (torch.cuda.max_memory_allocated() / (1024.0**2)) if device.type == "cuda" else 0.0
    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    rec = float(_score_recall(pred_text, targets))

    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res: dict[str, Any] = {
        "task": task_name,
        "trial": trial_idx,
        "hist_len": len(hist_ids),
        "targets": targets,
        "pred": pred_text,
        "recall": rec,
        "exact": bool(rec >= 1.0 - 1e-9),
        "prefill_sec": round(prefill_sec, 3),
        "prefill_tok_s": round(len(hist_ids) / max(prefill_sec, 1e-6), 2),
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_s": round(max(1, len(gen_ids) - 1) / max(dec_sec, 1e-6), 2),
        "peak_vram_mib": round(peak_mib, 2),
        "mean_uniq_unfolded": round(mean_uniq, 2),
        "last_adaptive_k_mean": round(float(ms.get("last_adaptive_k_mean", 0.0)), 3),
        "last_radar_pr_mean": round(float(ms.get("last_radar_pr_mean", 0.0)), 3),
        "cold_occupied_mib": round(float(ms.get("cold_occupied_mib", 0.0)), 2),
        "cold_resident_mib": round(float(ms.get("cold_resident_mib", 0.0)), 2),
        "total_resident_mib": round(float(ms.get("total_resident_mib", 0.0)), 2),
    }
    if rank_diag:
        hit_fracs = [d["hit_frac"] for d in rank_diag.values()]
        env_hits = [d["hit_frac"] for d in rank_diag.values() if d["use_env"]]
        cent_hits = [d["hit_frac"] for d in rank_diag.values() if not d["use_env"]]
        res["rank_summary"] = {
            "mean_layer_head_hit_frac": round(sum(hit_fracs) / max(1, len(hit_fracs)), 4),
            "env_layers_hit_frac": round(sum(env_hits) / max(1, len(env_hits)), 4) if env_hits else 0.0,
            "cent_layers_hit_frac": round(sum(cent_hits) / max(1, len(cent_hits)), 4) if cent_hits else 0.0,
            "layers_with_any_top16_hit": sum(1 for d in rank_diag.values() if d["top16_heads"] > 0),
            "layers_with_any_top48_hit": sum(1 for d in rank_diag.values() if d["top48_heads"] > 0),
            "total_folded_layers": len(rank_diag),
            "per_layer": {str(k): v for k, v in sorted(rank_diag.items())},
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--out", default="/content/diag_v06_131k_and_16k.json")
    ap.add_argument("--phase", default="all", choices=("all", "diag131k", "bench16k", "frontier"))
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"=== v0.6 Beyond-Native Diagnostic & Upgrade Suite on {gpu_name} ({args.model}, {args.dtype}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    native_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    book_text, book_src, book_sha = _load_corpus(args.corpus, min_chars=2_500_000)
    print(f"Loaded {book_src} ({len(book_text):,} chars, sha256={book_sha[:16]}...), native_pos={native_pos}", flush=True)

    report: dict[str, Any] = {
        "model": args.model,
        "dtype": args.dtype,
        "device": gpu_name,
        "native_max_pos": native_pos,
        "book_source": book_src,
        "book_sha256": book_sha,
        "prefill_chunk": args.prefill_chunk,
        "phase1_131k_diag": {},
        "phase2_16k_4task": {},
        "phase3_frontier": {},
    }

    base_fast = dict(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=0, keep_inactive_radars=False,
        cold_bits=3, radar_mode="depth_adaptive_ir", seam_halo=8,
        dense_first_layers=2, rebase_positions=True, offload_cold_to_cpu=False,
    )

    if args.phase in ("all", "diag131k"):
        print("\n--- Phase 1: 131,072 (4.0x Native) Oracle Coverage, Precision & Geometry Matrix ---", flush=True)
        tasks_131k = build_extended_ruler_tasks(
            tok, book_text, hist_len=131072, window_size=256, sink_tokens=4, n_per_task=2, seed=args.seed
        )["niah_single"]
        needle_locs = [
            _find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32)
            for it in tasks_131k
        ]
        report["phase1_needle_locs"] = needle_locs
        print(f"131K needle blocks: {[loc['target_block_ids'] for loc in needle_locs]}", flush=True)

        # Ordered scientific matrix: isolate (a) routing vs (b) 3-bit vs (c) dense RoPE vs (d) pure-geometry upgrades!
        arms_131k: list[tuple[str, FoldKVConfig, bool]] = [
            (
                "diag_raw_dense2_k16_fastprefill",
                FoldKVConfig(**base_fast),
                False,
            ),
            (
                "diag_oracle_3bit_raw_dense2",
                FoldKVConfig(**base_fast),
                True,
            ),
            (
                "diag_dense2_slow_clamp_k16",
                FoldKVConfig(**base_fast, dense_rope_mode="slow_clamp", dense_native_max_pos=native_pos),
                False,
            ),
            (
                "diag_dense2_slow_clamp_oracle_3bit",
                FoldKVConfig(**base_fast, dense_rope_mode="slow_clamp", dense_native_max_pos=native_pos),
                True,
            ),
            (
                "diag_dense2_rebased_fp16_k48",
                FoldKVConfig(**base_fast, dense_rope_mode="rebased_fp16", dense_rebased_k=48),
                False,
            ),
            (
                "diag_slow_clamp_unitcent_sync_lock_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", seam_halo=8,
                    dense_first_layers=2, dense_rope_mode="slow_clamp", dense_native_max_pos=native_pos,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
                False,
            ),
            (
                "diag_slow_clamp_depth_schur_sync_lock_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="schur_proj", seam_halo=8,
                    dense_first_layers=2, dense_rope_mode="slow_clamp", dense_native_max_pos=native_pos,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
                False,
            ),
            (
                "diag_rebased_fp16_unitcent_sync_lock_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", seam_halo=8,
                    dense_first_layers=2, dense_rope_mode="rebased_fp16", dense_rebased_k=48,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
                False,
            ),
            (
                "diag_rebased_fp16_depth_schur_sync_lock_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="schur_proj", seam_halo=8,
                    dense_first_layers=2, dense_rope_mode="rebased_fp16", dense_rebased_k=48,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
                False,
            ),
        ]

        # Also test exact FP16 oracle (both raw and slow_clamp dense2) when VRAM >= 20 GiB (L4 / G4)
        vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024.0**3)) if dev.type == "cuda" else 0.0
        if vram_gib >= 20.0:
            fp16_offload = bool(vram_gib < 40.0)
            arms_131k.insert(
                2,
                (
                    "diag_oracle_fp16_raw_dense2",
                    FoldKVConfig(**{**base_fast, "cold_bits": None, "offload_cold_to_cpu": fp16_offload}),
                    True,
                ),
            )
            arms_131k.insert(
                5,
                (
                    "diag_dense2_slow_clamp_oracle_fp16",
                    FoldKVConfig(
                        **{
                            **base_fast,
                            "cold_bits": None,
                            "offload_cold_to_cpu": fp16_offload,
                            "dense_rope_mode": "slow_clamp",
                            "dense_native_max_pos": native_pos,
                        }
                    ),
                    True,
                ),
            )

        best_131k_arm: tuple[str, FoldKVConfig] | None = None
        for aname, fcfg, use_oracle in arms_131k:
            rows = []
            for ti, it in enumerate(tasks_131k):
                t_blks = needle_locs[ti]["target_block_ids"]
                r = _run_prefill_and_eval(
                    model, tok, it, fcfg, device=dev, prefill_chunk=args.prefill_chunk,
                    oracle_force_blocks=(t_blks if use_oracle else None),
                    record_target_ranks=t_blks,
                )
                rows.append(r)
                rs = r.get("rank_summary", {})
                print(
                    f"  [131K] {aname} t{ti}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                    f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms dec={r['decode_tok_s']}t/s "
                    f"vram={r['peak_vram_mib']:.0f}MiB hit={rs.get('mean_layer_head_hit_frac',0):.2f} "
                    f"(env={rs.get('env_layers_hit_frac',0):.2f},cent={rs.get('cent_layers_hit_frac',0):.2f}, "
                    f"top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)})",
                    flush=True,
                )
            n_exact = sum(1 for r in rows if r["exact"])
            report["phase1_131k_diag"][aname] = {
                "exact_count": n_exact,
                "n_trials": len(rows),
                "mean_recall": sum(r["recall"] for r in rows) / len(rows),
                "mean_prefill_sec": round(sum(r["prefill_sec"] for r in rows) / len(rows), 3),
                "mean_prefill_tok_s": round(sum(r["prefill_tok_s"] for r in rows) / len(rows), 2),
                "mean_ttft_ms": round(sum(r["ttft_ms"] for r in rows) / len(rows), 2),
                "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in rows) / len(rows), 2),
                "max_vram_mib": max(r["peak_vram_mib"] for r in rows),
                "rows": rows,
            }
            if (not use_oracle) and n_exact == len(rows) and best_131k_arm is None:
                best_131k_arm = (aname, fcfg)
            Path(args.out).write_text(json.dumps(report, indent=2))

        # Phase 3: If any non-oracle pure-geometry arm achieved 2/2 exact at 131K, push to 196K (6x) & 262K (8x)!
        if args.phase in ("all", "frontier") and best_131k_arm is not None:
            win_name, win_cfg = best_131k_arm
            print(f"\n--- Phase 3: Frontier Push ({win_name}) at 196,608 (6.0x) & 262,144 (8.0x Native) ---", flush=True)
            for L_f in (196608, 262144):
                t_f = build_extended_ruler_tasks(
                    tok, book_text, hist_len=L_f, window_size=256, sink_tokens=4, n_per_task=2, seed=args.seed
                )["niah_single"]
                locs_f = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in t_f]
                rows_f = []
                for ti, it in enumerate(t_f):
                    r = _run_prefill_and_eval(
                        model, tok, it, win_cfg, task_name="niah_single", device=dev, prefill_chunk=args.prefill_chunk,
                        record_target_ranks=locs_f[ti]["target_block_ids"],
                    )
                    rows_f.append(r)
                    print(
                        f"  [{L_f}] {win_name} t{ti}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                        f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms dec={r['decode_tok_s']}t/s "
                        f"vram={r['peak_vram_mib']:.0f}MiB",
                        flush=True,
                    )
                report["phase3_frontier"][f"{win_name}_{L_f}"] = {
                    "arm": win_name,
                    "hist_len": L_f,
                    "exact_count": sum(1 for r in rows_f if r["exact"]),
                    "n_trials": len(rows_f),
                    "mean_recall": sum(r["recall"] for r in rows_f) / len(rows_f),
                    "mean_prefill_sec": round(sum(r["prefill_sec"] for r in rows_f) / len(rows_f), 3),
                    "max_vram_mib": max(r["peak_vram_mib"] for r in rows_f),
                    "rows": rows_f,
                }
                Path(args.out).write_text(json.dumps(report, indent=2))

    if args.phase in ("all", "bench16k"):
        print("\n--- Phase 2: 16K 4-Task Calibration (std-PR + Bath Centering + Fast Prefill) ---", flush=True)
        tasks_16k = build_extended_ruler_tasks(
            tok, book_text, hist_len=16384, window_size=256, sink_tokens=4, n_per_task=2, seed=args.seed
        )
        sel_tasks = ["niah_single", "niah_multikey", "qa_multidoc", "cwe_aggregation"]
        arms_16k: list[tuple[str, FoldKVConfig]] = [
            (
                "v06_dense2_fullunfold_std04_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", seam_halo=8, dense_first_layers=2,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v06_dense2_fastpre0_std04_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", seam_halo=8, dense_first_layers=2,
                    adaptive_k_max=48, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v06_dense2_fastpre0_std05_schur_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="schur_proj", seam_halo=8, dense_first_layers=2,
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v06_dense2_fastpre0_std05_unitcent_sync_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", seam_halo=8, dense_first_layers=2,
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True,
                    offload_cold_to_cpu=False,
                ),
            ),
        ]
        for aname, fcfg in arms_16k:
            by_task: dict[str, Any] = {}
            all_rows = []
            for tname in sel_tasks:
                t_rows = []
                for it in tasks_16k[tname]:
                    r = _run_prefill_and_eval(
                        model, tok, it, fcfg, task_name=tname, device=dev, prefill_chunk=args.prefill_chunk
                    )
                    t_rows.append(r)
                    all_rows.append(r)
                by_task[tname] = {
                    "mean_recall": round(sum(r["recall"] for r in t_rows) / len(t_rows), 4),
                    "mean_k": round(sum(r["last_adaptive_k_mean"] for r in t_rows) / len(t_rows), 2),
                    "mean_pr": round(sum(r["last_radar_pr_mean"] for r in t_rows) / len(t_rows), 2),
                    "mean_uniq": round(sum(r["mean_uniq_unfolded"] for r in t_rows) / len(t_rows), 1),
                    "mean_prefill_sec": round(sum(r["prefill_sec"] for r in t_rows) / len(t_rows), 2),
                    "rows": t_rows,
                }
            macro4 = sum(by_task[t]["mean_recall"] for t in sel_tasks) / 4.0
            ret_qa = sum(by_task[t]["mean_recall"] for t in sel_tasks[:3]) / 3.0
            mean_pre = sum(r["prefill_sec"] for r in all_rows) / len(all_rows)
            max_vram = max(r["peak_vram_mib"] for r in all_rows)
            report["phase2_16k_4task"][aname] = {
                "macro_all4": round(macro4, 4),
                "ret_qa_macro": round(ret_qa, 4),
                "mean_prefill_sec": round(mean_pre, 2),
                "max_vram_mib": round(max_vram, 1),
                "by_task": by_task,
            }
            print(
                f"  [16K] {aname}: macro4={macro4*100:.1f}% ret+qa={ret_qa*100:.1f}% "
                f"(s1={by_task['niah_single']['mean_recall']*100:.0f}%[k={by_task['niah_single']['mean_k']}] "
                f"mk={by_task['niah_multikey']['mean_recall']*100:.0f}%[k={by_task['niah_multikey']['mean_k']}] "
                f"qa={by_task['qa_multidoc']['mean_recall']*100:.0f}%[k={by_task['qa_multidoc']['mean_k']}] "
                f"cwe={by_task['cwe_aggregation']['mean_recall']*100:.0f}%) "
                f"pre={mean_pre:.1f}s vram={max_vram:.0f}MiB",
                flush=True,
            )
            Path(args.out).write_text(json.dumps(report, indent=2))

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved full diagnostic report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
