#!/usr/bin/env python3
"""v0.9 Unified Whole-System Benchmark — Weight Compression + Quantization + Zero-Backprop Healing + Fold-KV.

Evaluates the COMPLETE Coherence Lattice stack end-to-end on the exact same frozen model with
strictly disjoint calibration/evaluation datasets, fair external stock-INT4 weight control,
and honest side-by-side weight, cold-KV, hot-KV, VRAM, speed, fluency, reasoning, and long-context
exact-recall accounting:

  Disjoint Datasets (zero leakage; refuses silent synthetic fallback):
    - Calibration:  Salesforce/wikitext (`wikitext-2-raw-v1`, train, 8,192 tokens)
    - Book fluency: emozilla/pg19 (validation, 4,096 tokens PPL)
    - OOD Science:  allenai/ai2_arc (`ARC-Easy`, validation, n=100)
    - OOD Reading:  google/boolq (`validation`, n=100, non-extractive Yes/No)
    - Long Context: 16K 4-task (`lightpre4` un-chopped) + 131K (4.0x native) varied-depth [0.20, 0.50, 0.80]

  Progressive Causal Arms:
    0. `0_pristine_fp16`:           Unmodified FP16 + v0.8 3-bit KIVI FoldKV (+ isolated 2/3-bit Hadamard-LM A/B)
    1. `1_stock_w4_baseline`:       Fair external control — plain uniform group-128 INT4 (4.125 b/w, zero CLR geometry)
    2a. `2a_clr_tq4_matched`:       Exact bit-matched Coherence RHT+Lloyd-Max TQ4 (4b all, G128, 0 boundary -> 4.125 b/w,
                                    0 bytes delta vs Stock W4; isolates pure RHT+Lloyd-Max gain!)
    2b. `2b_clr_tq4_role`:          Coherence Tensor-Role TQ4 (4b attn QKV/FFN-read, 3b low-kick FFN-read, 6b residual
                                    write-back down_proj+o_proj, 8b boundary)
    3. `3_unified_stack_unhealed`:  Anatomy -> physical GQA compaction + SplitUV(0.25) + CLR-Role TQ4 (exact same
                                    role precisions incl. 6b o_proj, unhealed)
    4. `4_unified_healed_kivi3`:    Arm 3 + full-rank 8,192-tok zero-backprop Tuning Fork (`o_proj`, re-quantized at
                                    exact same 6b role precision -> 0 bytes delta vs Arm 3!) + v0.8 3-bit KIVI FoldKV
    5. `5_unified_healed_hadamard2`:Same Arm 4 weights + v0.9 Hadamard-Rotated Lloyd-Max mixed 2/3-bit Cold
                                    FoldKV (~6.8-7.4x cold KV compression!) + LivingCache 0.0
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coherence_llm import FoldKVConfig, LivingCache, anatomy, attach_fold_memory, heal, optimize
from coherence_llm.model_adapter import get_attention_module, get_output_projection, get_transformer_layers, inspect_model
from coherence_llm.optimize.tq_quant import (
    WeightQuantReport,
    _build_weight_report,
    _packed_bytes_rht,
    _packed_bytes_uniform,
    quantize_model_clr_tq,
    quantize_model_stock_uniform_w4,
    quantize_tensor_group_uniform,
    quantize_tensor_rht_lloyd_max,
)
from gates.bench_full_stack_unified_v08 import (
    _build_pg19_eval_blocks,
    _eval_16k_suite,
    _eval_arc_mc,
    _eval_lm_ce_ppl,
    _eval_long_varied_depth,
    _load_arc_easy_eval,
    _load_wikitext2_calibration,
    _total_kv_heads,
)
from gates.bench_ruler_extended_prod import build_extended_ruler_tasks
from gates.bench_v07_subblock_and_bulk_speed import build_varied_depth_niah_tasks
from gates.diag_beyond_native_131k import _find_needle_blocks, _load_corpus


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _clear(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def _load_boolq_eval(n_items: int = 100) -> tuple[list[dict[str, Any]], str]:
    """Load real google/boolq validation items for non-extractive reading comprehension."""
    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    items: list[dict[str, Any]] = []
    for row in ds:
        passage = str(row["passage"]).strip()
        # Keep passages bounded so single-item forward stays snappy and comparable across models
        if len(passage) > 1200:
            passage = passage[:1200]
        question = str(row["question"]).strip()
        ans = bool(row["answer"])
        items.append({"passage": passage, "question": question, "answer_idx": 0 if ans else 1})
        if len(items) >= n_items:
            break
    return items, f"hf:google/boolq:validation:n={len(items)}"


@torch.inference_mode()
def _eval_boolq(model: Any, tok: Any, items: list[dict[str, Any]], dev: torch.device) -> dict[str, Any]:
    """Zero-shot conditional log-likelihood Yes/No accuracy on BoolQ."""
    yes_ids = tok.encode(" Yes", add_special_tokens=False)
    no_ids = tok.encode(" No", add_special_tokens=False)
    correct = 0
    for it in items:
        prompt = f"Passage: {it['passage']}\nQuestion: {it['question']}?\nAnswer:"
        pref_ids = tok.encode(prompt, add_special_tokens=True)
        scores = []
        for c_ids in (yes_ids, no_ids):
            full = torch.tensor([pref_ids + c_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=full, use_cache=False).logits.float()
            start = len(pref_ids) - 1
            end = len(pref_ids) + len(c_ids) - 1
            logp = F.log_softmax(logits[0, start:end, :], dim=-1)
            tgt = full[0, len(pref_ids) :]
            scores.append(float(logp.gather(1, tgt.unsqueeze(1)).mean().item()))
        pred_idx = 0 if scores[0] >= scores[1] else 1
        if pred_idx == it["answer_idx"]:
            correct += 1
    n = max(len(items), 1)
    return {"correct": correct, "n": len(items), "acc": round(correct / n, 4)}


def _requantize_healed_o_proj(
    model: Any,
    base_report: WeightQuantReport,
    *,
    bits_o_healed: int = 6,
    bits_boundary: int = 8,
    boundary_first: int = 2,
    boundary_last: int = 2,
    block_size: int = 64,
    seed: int = 42,
) -> WeightQuantReport:
    """Honestly re-quantize Tuning-Fork-healed ``o_proj`` weights so ZERO hidden FP16 weights remain.

    Uses exact integer byte accounting (zero MiB rounding drift) and matches the pre-healing
    ``attn_o`` precision when ``bits_o_healed == base_report.role_bit_summary['attn_o']`` (delta == 0 B).
    """
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    boundary_set = set(range(min(boundary_first, n_layers))) | set(range(max(0, n_layers - boundary_last), n_layers))
    orig_packed_linear_bytes = int(base_report.packed_linear_bytes)
    old_o_bits_default = int(base_report.role_bit_summary.get("attn_o", base_report.role_bit_summary.get("attn", 4)))
    delta_bytes = 0
    with torch.no_grad():
        for li, layer in enumerate(layers):
            o_proj = get_output_projection(get_attention_module(layer))
            if not isinstance(o_proj, nn.Linear):
                continue
            rows, cols = int(o_proj.weight.shape[0]), int(o_proj.weight.shape[1])
            is_bound = li in boundary_set
            nb_new = bits_boundary if is_bound else bits_o_healed
            nb_old = bits_boundary if is_bound else old_o_bits_default
            s_mod = int(seed) + li * 1009 + 53
            if nb_new >= 8:
                wq, pb_new = quantize_tensor_group_uniform(o_proj.weight.data, n_bits=nb_new, group_size=128)
            else:
                wq, pb_new = quantize_tensor_rht_lloyd_max(
                    o_proj.weight.data, n_bits=nb_new, block_size=block_size, seed=s_mod, dual_scale=False
                )
            o_proj.weight.data.copy_(wq)
            if nb_old >= 8:
                pb_old = _packed_bytes_uniform(rows, cols, nb_old, group_size=128)
            else:
                pb_old = _packed_bytes_rht(rows, cols, nb_old, block_size, dual_scale=False)
            delta_bytes += pb_new - pb_old

    role_summary = dict(base_report.role_bit_summary)
    role_summary["o_proj_healed_requant"] = bits_o_healed
    return _build_weight_report(
        method=f"{base_report.method}_healed_o{bits_o_healed}",
        model=model,
        modules_quantized=base_report.modules_quantized,
        quantized_params=base_report.quantized_linear_params,
        packed_linear_bytes=max(1, orig_packed_linear_bytes + delta_bytes),
        role_bit_summary=role_summary,
    )


@torch.inference_mode()
def _measure_o_proj_rel_err(
    model: Any,
    cal_ids: torch.Tensor,
    pristine_targets: Any,
    *,
    batch_size: int = 4,
    device: torch.device,
) -> dict[str, Any]:
    """Measure exact post-requantization ``o_proj`` relative L2 error against ``pristine_targets``."""
    layers = get_transformer_layers(model)
    ids = cal_ids.unsqueeze(0) if cal_ids.ndim == 1 else cal_ids
    selected = sorted(pristine_targets.o_proj_outputs.keys())
    y_cur: dict[int, list[torch.Tensor]] = {li: [] for li in selected}
    hooks: list[Any] = []
    for li in selected:
        o_proj = get_output_projection(get_attention_module(layers[li]))
        if isinstance(o_proj, nn.Linear):
            def _mk(l_i: int):
                def _hk(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    y_cur[l_i].append(out.detach().reshape(-1, out.shape[-1]).float().cpu())
                return _hk
            hooks.append(o_proj.register_forward_hook(_mk(li)))
    try:
        for i in range(0, ids.shape[0], batch_size):
            model(input_ids=ids[i : i + batch_size].to(device), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
    per_layer: dict[int, float] = {}
    for li in selected:
        if not y_cur[li]:
            continue
        yc = torch.cat(y_cur[li], dim=0)
        yt = pristine_targets.o_proj_outputs[li]
        denom = float(yt.norm().clamp_min(1e-8).item())
        per_layer[li] = float((yt - yc).norm().item()) / denom
    mean_err = float(sum(per_layer.values()) / len(per_layer)) if per_layer else 0.0
    return {"mean_o_proj_err_after_requant": mean_err, "per_layer_after_requant": per_layer}


def _run_living_cache_probe(
    model: Any,
    probe_ids: torch.Tensor,
    fcfg: FoldKVConfig,
    dev: torch.device,
) -> dict[str, Any]:
    """Verify exact 0.0-drift LivingCache SHA-256 round-trip at 1,024 tokens (23 archived blocks > k=16)."""
    _clear(dev)
    with attach_fold_memory(model, fcfg) as fc_live:
        with torch.inference_mode():
            with fc_live.bulk_prefill():
                for c0 in range(0, 1024, 256):
                    model(input_ids=probe_ids[:, c0 : c0 + 256], past_key_values=fc_live, use_cache=True)
            with tempfile.TemporaryDirectory() as td:
                lpath, sha = LivingCache.save(fc_live, Path(td) / "unified_v09.lcache")
                fc_rel = LivingCache.load(lpath, device=dev, verify=True)
                file_mib = round(lpath.stat().st_size / (1024.0 ** 2), 3)
            mstats = fc_live.memory_stats()
            out_live = model(input_ids=probe_ids[:, 1024:1040], past_key_values=fc_live, use_cache=True).logits
    with attach_fold_memory(model, fc_rel):
        with torch.inference_mode():
            out_rel = model(input_ids=probe_ids[:, 1024:1040], past_key_values=fc_rel, use_cache=True).logits
    diff = float((out_live - out_rel).abs().max().item())
    return {
        "seq_len_saved": 1024,
        "archived_blocks_per_layer": int(mstats["archived_blocks_per_layer"]),
        "cold_occupied_mib": round(float(mstats["cold_occupied_mib"]), 3),
        "file_mib": file_mib,
        "sha256_prefix": sha[:16],
        "resume_max_logit_diff": diff,
        "exact_zero_drift": diff == 0.0,
    }


def _reload_fresh_model(model_id: str, dt: torch.dtype, dev: torch.device, *, local_only: bool) -> Any:
    _clear(dev)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, local_files_only=local_only).to(dev).eval()
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--corpus", default="/content/pg19_val.txt")
    ap.add_argument("--out", default="/content/bench_v09_unified_whole_system.json")
    ap.add_argument("--hist-len", type=int, default=131072)
    ap.add_argument("--depths", default="0.20,0.50,0.80")
    ap.add_argument("--cal-tokens", type=int, default=8192)
    ap.add_argument("--arc-n", type=int, default=100)
    ap.add_argument("--boolq-n", type=int, default=100)
    ap.add_argument("--cut-ratio", type=float, default=0.25)
    ap.add_argument("--compact-frac", type=float, default=0.28)
    ap.add_argument("--offload-cold", action="store_true")
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--skip-stock-131k", action="store_true")
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    depths = tuple(float(x.strip()) for x in args.depths.split(",") if x.strip())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    locked_sha = _git_head()
    print(f"=== v0.9 Unified Whole-System Suite on {gpu_name} ({args.model}, {args.dtype}, sha={locked_sha[:10]}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = _reload_fresh_model(args.model, dt, dev, local_only=False)
    spec = inspect_model(model, block_size=32)
    params_pristine = sum(int(p.numel()) for p in model.parameters())
    kv_heads_pristine = _total_kv_heads(model, spec.head_dim)
    native_pos = int(getattr(model.config, "max_position_embeddings", 32768))

    book_text, book_src, book_sha = _load_corpus(args.corpus, min_chars=2_500_000)
    if book_src == "synthetic_fallback" and not args.allow_synthetic_fallback:
        raise RuntimeError("Refusing silent synthetic_fallback corpus; pass a verified PG-19 file or --allow-synthetic-fallback.")
    cal_ids, cal_src, cal_sha = _load_wikitext2_calibration(tok, total_tokens=args.cal_tokens, seq_len=256)
    pg19_eval_ids = _build_pg19_eval_blocks(tok, book_text, n_blocks=16, seq_len=256)
    probe_ids = pg19_eval_ids[:5].reshape(1, -1).to(dev)
    arc_items, arc_src = _load_arc_easy_eval(n_items=args.arc_n)
    boolq_items, boolq_src = _load_boolq_eval(n_items=args.boolq_n)

    tasks_16k = (
        None
        if args.skip_16k
        else build_extended_ruler_tasks(tok, book_text, hist_len=16384, window_size=256, sink_tokens=4, n_per_task=2, seed=2027)
    )
    tasks_long = build_varied_depth_niah_tasks(
        tok, book_text, hist_len=args.hist_len, depths=depths, window_size=256, sink_tokens=4, seed=2028
    )
    locs_long = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in tasks_long]

    c_start = max(2, spec.num_layers // 3)
    c_count = max(2, int(round(spec.num_layers * args.compact_frac)))
    compact_layers = list(range(c_start, min(spec.num_layers - 2, c_start + c_count)))

    fcfg_kivi3 = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3, cold_codec="kivi",
        radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
        adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )
    fcfg_hadamard2 = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=0, keep_inactive_radars=False,
        cold_bits=2, cold_bits_boundary=3, cold_codec="hadamard_lm", cold_rotate_seed=1337,
        radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
        adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )
    fcfg_16k_kivi3 = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=4, prefill_unfold_stride=1, keep_inactive_radars=False, cold_bits=3, cold_codec="kivi",
        radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
        adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )
    fcfg_16k_hadamard2 = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=4, prefill_unfold_stride=1, keep_inactive_radars=False,
        cold_bits=2, cold_bits_boundary=3, cold_codec="hadamard_lm", cold_rotate_seed=1337,
        radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
        adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )

    out_path = Path(args.out)
    report: dict[str, Any] = {
        "benchmark": "v09_unified_whole_system",
        "locked_sha": locked_sha,
        "model": args.model,
        "dtype": args.dtype,
        "device": gpu_name,
        "native_max_pos": native_pos,
        "calibration_source": cal_src,
        "calibration_sha256": cal_sha,
        "calibration_tokens": int(cal_ids.numel()),
        "eval_pg19_source": book_src,
        "eval_pg19_sha256": book_sha,
        "eval_arc_source": arc_src,
        "eval_boolq_source": boolq_src,
        "params_pristine": params_pristine,
        "fp16_pristine_mib": round((params_pristine * 2) / (1024.0 ** 2), 2),
        "kv_heads_pristine": kv_heads_pristine,
        "compact_layers": compact_layers,
        "split_uv_cut_ratio": args.cut_ratio,
        "hist_len_long": args.hist_len,
        "depths": list(depths),
        "arms": {},
    }

    # --- ARM 0: Pristine FP16 Baseline + Anatomy + Pristine o_proj Targets ---
    print("\n=== ARM 0: Pristine FP16 Baseline + v0.8 KIVI-3 vs v0.9 Hadamard-LM 2/3-bit ===", flush=True)
    _clear(dev)
    lm_0 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_0 = _eval_arc_mc(model, tok, arc_items, dev)
    bq_0 = _eval_boolq(model, tok, boolq_items, dev)
    print(f"  [Pristine] PG-19 PPL={lm_0['ppl']} (CE={lm_0['ce']}), ARC-Easy={arc_0['acc']*100:.1f}%, BoolQ={bq_0['acc']*100:.1f}%", flush=True)
    arm0: dict[str, Any] = {"pg19_lm": lm_0, "arc_easy": arc_0, "boolq": bq_0}
    if tasks_16k is not None:
        arm0["eval_16k_kivi3"] = _eval_16k_suite(model, tok, tasks_16k, fcfg_16k_kivi3, dev)
        print(f"  [Pristine 16K kivi3] macro4={arm0['eval_16k_kivi3']['macro_all4']*100:.1f}% ret+qa={arm0['eval_16k_kivi3']['ret_qa_macro']*100:.1f}% pre={arm0['eval_16k_kivi3']['mean_prefill_sec']}s", flush=True)
    arm0["eval_long_131k_kivi3"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_kivi3, dev, hist_len=args.hist_len, label="Pristine-KIVI3"
    )
    arm0["eval_long_131k_hadamard2"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_hadamard2, dev, hist_len=args.hist_len, label="Pristine-Had2"
    )
    report["arms"]["0_pristine_fp16"] = arm0
    out_path.write_text(json.dumps(report, indent=2))

    # Capture Lohe Anatomy & Pristine o_proj targets ONCE on strictly disjoint WikiText-2 train!
    print(f"\n=== Disjoint WikiText-2 Anatomy Scan + Pristine o_proj Capture ({cal_ids.numel():,} tokens) ===", flush=True)
    _clear(dev)
    anat_rep = anatomy.scan(model, cal_ids[:8], block_size=32, batch_size=2, device=dev)
    pristine_targets = heal.capture_pristine_targets(model, cal_ids, targets=("o_proj",), batch_size=4, device=dev)

    # --- ARM 1: Fair External Control — Stock Uniform Group-128 INT4 (Zero CLR Geometry) ---
    print("\n=== ARM 1: Fair External Control — Stock Uniform Group-128 INT4 ===", flush=True)
    t_q = time.perf_counter()
    wq_stock = quantize_model_stock_uniform_w4(model, n_bits=4, group_size=128)
    print(
        f"  [Stock W4] {wq_stock.fp16_total_mib:.1f} -> {wq_stock.packed_total_mib:.1f} MiB "
        f"({wq_stock.total_compression_ratio:.2f}x total, {wq_stock.linear_compression_ratio:.2f}x linear, "
        f"{wq_stock.avg_linear_bits_effective:.2f} b/w) in {time.perf_counter()-t_q:.1f}s",
        flush=True,
    )
    lm_1 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_1 = _eval_arc_mc(model, tok, arc_items, dev)
    bq_1 = _eval_boolq(model, tok, boolq_items, dev)
    print(f"  [Stock W4] PG-19 PPL={lm_1['ppl']} (CE={lm_1['ce']}), ARC-Easy={arc_1['acc']*100:.1f}%, BoolQ={bq_1['acc']*100:.1f}%", flush=True)
    arm1: dict[str, Any] = {"weight_quant": wq_stock.to_dict(), "pg19_lm": lm_1, "arc_easy": arc_1, "boolq": bq_1}
    if not args.skip_stock_131k:
        arm1["eval_long_131k_kivi3"] = _eval_long_varied_depth(
            model, tok, tasks_long, locs_long, fcfg_kivi3, dev, hist_len=args.hist_len, label="StockW4-KIVI3"
        )
    report["arms"]["1_stock_w4_baseline"] = arm1
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 2A: Exact Bit-Matched Coherence RHT+Lloyd-Max TQ4 (4.125 b/w, 0 B delta vs Stock W4!) ---
    print("\n=== ARM 2A: Exact Bit-Matched Coherence RHT+Lloyd-Max TQ4 (4b all, G128, 0 boundary -> 0 B delta vs Stock W4) ===", flush=True)
    del model
    model = _reload_fresh_model(args.model, dt, dev, local_only=True)
    t_q = time.perf_counter()
    wq_2a = quantize_model_clr_tq(
        model, anat_rep, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4, bits_boundary=4,
        boundary_first=0, boundary_last=0, block_size=128, dual_scale=False, seed=42,
    )
    if wq_2a.packed_linear_bytes != wq_stock.packed_linear_bytes:
        raise RuntimeError(
            f"Arm 2A byte mismatch vs Stock W4: {wq_2a.packed_linear_bytes} != {wq_stock.packed_linear_bytes}"
        )
    lm_2a = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_2a = _eval_arc_mc(model, tok, arc_items, dev)
    bq_2a = _eval_boolq(model, tok, boolq_items, dev)
    print(
        f"  [CLR TQ4-Matched] {wq_2a.packed_total_mib:.2f} MiB ({wq_2a.total_compression_ratio:.2f}x total, "
        f"{wq_2a.avg_linear_bits_effective:.3f} b/w, delta={wq_2a.packed_linear_bytes - wq_stock.packed_linear_bytes} B, "
        f"{time.perf_counter()-t_q:.1f}s) | PG-19 PPL={lm_2a['ppl']}, ARC={arc_2a['acc']*100:.1f}%, BoolQ={bq_2a['acc']*100:.1f}%",
        flush=True,
    )
    report["arms"]["2a_clr_tq4_matched"] = {
        "weight_quant": wq_2a.to_dict(), "pg19_lm": lm_2a, "arc_easy": arc_2a, "boolq": bq_2a
    }
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 2B: Coherence Tensor-Role TQ4 (4b QKV/read, 3b low-kick, 6b write-back down+o_proj, 8b boundary) ---
    print("\n=== ARM 2B: Coherence Tensor-Role TQ4 (4b QKV/read, 3b low-kick, 6b down+o_proj, 8b boundary) ===", flush=True)
    del model
    model = _reload_fresh_model(args.model, dt, dev, local_only=True)
    t_q = time.perf_counter()
    wq_2b = quantize_model_clr_tq(
        model, anat_rep, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6, bits_boundary=8,
        bits_low_kick=3, low_kick_frac=0.25, boundary_first=2, boundary_last=2, block_size=64, dual_scale=False, seed=42,
    )
    lm_2b = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_2b = _eval_arc_mc(model, tok, arc_items, dev)
    bq_2b = _eval_boolq(model, tok, boolq_items, dev)
    print(
        f"  [CLR Role-TQ4] {wq_2b.packed_total_mib:.1f} MiB ({wq_2b.total_compression_ratio:.2f}x total, "
        f"{wq_2b.avg_linear_bits_effective:.2f} b/w, {time.perf_counter()-t_q:.1f}s) | "
        f"PG-19 PPL={lm_2b['ppl']}, ARC={arc_2b['acc']*100:.1f}%, BoolQ={bq_2b['acc']*100:.1f}%",
        flush=True,
    )
    report["arms"]["2b_clr_tq4_role"] = {
        "weight_quant": wq_2b.to_dict(), "pg19_lm": lm_2b, "arc_easy": arc_2b, "boolq": bq_2b
    }
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 3: UNIFIED WHOLE SYSTEM (Structural Compaction + SplitUV + CLR Role-TQ4), UNHEALED ---
    print("\n=== ARM 3: Unified Whole System (GQA Compact + SplitUV 0.25 + CLR Role-TQ4 incl. 6b o_proj), UNHEALED ===", flush=True)
    del model
    model = _reload_fresh_model(args.model, dt, dev, local_only=True)
    comp_rep = optimize.fold_kv_groups_mean_bias(model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=args.cut_ratio, block_size=32)
    params_struct = sum(int(p.numel()) for p in model.parameters())
    kv_heads_struct = _total_kv_heads(model, spec.head_dim)
    wq_3 = quantize_model_clr_tq(
        model, anat_rep, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6, bits_boundary=8,
        bits_low_kick=3, low_kick_frac=0.25, boundary_first=2, boundary_last=2, block_size=64, dual_scale=False, seed=42,
    )
    lm_3 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_3 = _eval_arc_mc(model, tok, arc_items, dev)
    bq_3 = _eval_boolq(model, tok, boolq_items, dev)
    ratio_vs_pristine_3 = round((params_pristine * 2) / max(wq_3.packed_total_bytes, 1), 3)
    print(
        f"  [Unified Unhealed] Params {params_pristine:,} -> {params_struct:,} "
        f"(-{(1 - params_struct/params_pristine)*100:.2f}%), KV heads {kv_heads_pristine} -> {kv_heads_struct}, "
        f"Packed total={wq_3.packed_total_mib:.2f} MiB ({ratio_vs_pristine_3:.2f}x vs FP16 pristine) | "
        f"PG-19 PPL={lm_3['ppl']}, ARC={arc_3['acc']*100:.1f}%, BoolQ={bq_3['acc']*100:.1f}%",
        flush=True,
    )
    report["arms"]["3_unified_stack_unhealed"] = {
        "params_after_structural": params_struct,
        "kv_heads_after": kv_heads_struct,
        "compaction_report": comp_rep.to_dict(),
        "split_uv_report": uv_rep.to_dict(),
        "weight_quant": wq_3.to_dict(),
        "total_weight_ratio_vs_pristine_fp16": ratio_vs_pristine_3,
        "pg19_lm": lm_3,
        "arc_easy": arc_3,
        "boolq": bq_3,
    }
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 4: UNIFIED WHOLE SYSTEM + FULL-RANK 8,192-TOK TUNING FORK (MATCHED 6b RE-QUANT -> 0 B DELTA!) + KIVI-3 ---
    print("\n=== ARM 4: Unified Whole System + Full-Rank 8,192-tok Tuning Fork (Matched 6b Re-Quant -> 0 B delta) + KIVI-3 ===", flush=True)
    t_h = time.perf_counter()
    tf_rep = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine_targets, batch_size=4, device=dev)
    wq_4 = _requantize_healed_o_proj(
        model, wq_3, bits_o_healed=6, bits_boundary=8, boundary_first=2, boundary_last=2, block_size=64, seed=42
    )
    if wq_4.packed_linear_bytes != wq_3.packed_linear_bytes:
        raise RuntimeError(
            f"Arm 4 vs Arm 3 precision confound: {wq_4.packed_linear_bytes} != {wq_3.packed_linear_bytes}"
        )
    post_req_err = _measure_o_proj_rel_err(model, cal_ids, pristine_targets, batch_size=4, device=dev)
    # Free ~2.88 GiB host-RAM pristine targets BEFORE 131K --offload-cold!
    del pristine_targets
    _clear(dev)
    ratio_vs_pristine_4 = round((params_pristine * 2) / max(wq_4.packed_total_bytes, 1), 3)
    lm_4 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_4 = _eval_arc_mc(model, tok, arc_items, dev)
    bq_4 = _eval_boolq(model, tok, boolq_items, dev)
    print(
        f"  [Unified Healed] o_proj err {tf_rep.mean_o_proj_err_before:.4f}->{tf_rep.mean_o_proj_err_after:.4f} (pre-rq) "
        f"->{post_req_err['mean_o_proj_err_after_requant']:.4f} (post-rq, delta={wq_4.packed_linear_bytes - wq_3.packed_linear_bytes} B, "
        f"{time.perf_counter()-t_h:.1f}s) | Packed total={wq_4.packed_total_mib:.2f} MiB ({ratio_vs_pristine_4:.2f}x vs FP16) | "
        f"PG-19 PPL={lm_4['ppl']}, ARC={arc_4['acc']*100:.1f}%, BoolQ={bq_4['acc']*100:.1f}%",
        flush=True,
    )
    tf_dict = tf_rep.to_dict()
    tf_dict["mean_o_proj_err_after_requant"] = post_req_err["mean_o_proj_err_after_requant"]
    tf_dict["o_proj_rel_err_after_requant"] = post_req_err["per_layer_after_requant"]
    arm4: dict[str, Any] = {
        "tuning_fork": tf_dict,
        "weight_quant_after_heal_requant": wq_4.to_dict(),
        "total_weight_ratio_vs_pristine_fp16": ratio_vs_pristine_4,
        "pg19_lm": lm_4,
        "arc_easy": arc_4,
        "boolq": bq_4,
    }
    if tasks_16k is not None:
        arm4["eval_16k_kivi3"] = _eval_16k_suite(model, tok, tasks_16k, fcfg_16k_kivi3, dev)
        print(f"  [Unified 16K kivi3] macro4={arm4['eval_16k_kivi3']['macro_all4']*100:.1f}% ret+qa={arm4['eval_16k_kivi3']['ret_qa_macro']*100:.1f}% pre={arm4['eval_16k_kivi3']['mean_prefill_sec']}s", flush=True)
    arm4["eval_long_131k_kivi3"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_kivi3, dev, hist_len=args.hist_len, label="Unified-KIVI3"
    )
    arm4["living_cache_kivi3"] = _run_living_cache_probe(model, probe_ids, fcfg_kivi3, dev)
    print(f"  [Unified LivingCache KIVI-3] diff={arm4['living_cache_kivi3']['resume_max_logit_diff']:.3e}, file={arm4['living_cache_kivi3']['file_mib']}MiB", flush=True)
    report["arms"]["4_unified_healed_kivi3"] = arm4
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 5: SAME UNIFIED HEALED WEIGHTS + v0.9 HADAMARD-ROTATED LLOYD-MAX MIXED 2/3-BIT COLD FOLDKV ---
    print("\n=== ARM 5: Unified Whole System + v0.9 Hadamard-Rotated Lloyd-Max Mixed 2/3-bit Cold FoldKV ===", flush=True)
    arm5: dict[str, Any] = {
        "weight_quant_ref": "same_as_4_unified_healed_kivi3",
        "total_weight_ratio_vs_pristine_fp16": ratio_vs_pristine_4,
    }
    if tasks_16k is not None:
        arm5["eval_16k_hadamard2"] = _eval_16k_suite(model, tok, tasks_16k, fcfg_16k_hadamard2, dev)
        print(f"  [Unified 16K hadamard2] macro4={arm5['eval_16k_hadamard2']['macro_all4']*100:.1f}% ret+qa={arm5['eval_16k_hadamard2']['ret_qa_macro']*100:.1f}% pre={arm5['eval_16k_hadamard2']['mean_prefill_sec']}s", flush=True)
    arm5["eval_long_131k_hadamard2"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_hadamard2, dev, hist_len=args.hist_len, label="Unified-Had2"
    )
    arm5["living_cache_hadamard2"] = _run_living_cache_probe(model, probe_ids, fcfg_hadamard2, dev)
    print(
        f"  [Unified LivingCache Hadamard-2/3b] diff={arm5['living_cache_hadamard2']['resume_max_logit_diff']:.3e}, "
        f"file={arm5['living_cache_hadamard2']['file_mib']}MiB, cold_occ={arm5['living_cache_hadamard2']['cold_occupied_mib']}MiB",
        flush=True,
    )
    report["arms"]["5_unified_healed_hadamard2"] = arm5

    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved v0.9 unified whole-system report to {out_path} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
