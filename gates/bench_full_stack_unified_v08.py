#!/usr/bin/env python3
"""Path A — Unified Full-Stack Compression + v0.8 Reversible Fold-KV Benchmark Suite.

Composes EVERY audited pillar of `coherence-llm` on the same frozen HuggingFace model
with strict train/eval domain disjointness, zero neural training/backprop, and honest
side-by-side weight vs. KV memory accounting:
  - Calibration corpus (strictly disjoint): WikiText-2 train (`Salesforce/wikitext`)
  - Held-out LM eval: real PG-19 validation books (`emozilla/pg19`)
  - Held-out OOD general reasoning eval: `allenai/ai2_arc` (`ARC-Easy`, validation, n=100)
  - Long-context evals: 16K 4-task (`lightpre4` un-chopped + `fastpre0`) & 131K (4.0x native)
    varied-depth `[0.20, 0.50, 0.80]` NIAH with v0.8 FoldKV + LivingCache SHA-256 round-trip.

Four causal arms on the exact same model weights:
  0. `pristine`: unmodified baseline + v0.8 FoldKV
  1. `compressed_unhealed`: Lohe Anatomy -> physical GQA compaction (`compact=True`) -> SplitUV Q/K (`0.25`)
  2A. `healed_tiny_768tok_control`: underdetermined 768-token Tuning Fork (negative calibration control)
  2B. `healed_fullrank_8192tok_full_stack`: full-rank 8,192-token zero-backprop Tuning Fork (`o_proj` only)
      paired with v0.8 FoldKV + LivingCache SHA-256 exact `0.0` drift verification.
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coherence_llm import FoldKVConfig, LivingCache, anatomy, attach_fold_memory, heal, optimize
from coherence_llm.model_adapter import get_attention_module, get_output_projection, get_transformer_layers, inspect_model
from gates.bench_ruler_extended_prod import build_extended_ruler_tasks
from gates.bench_v07_subblock_and_bulk_speed import build_varied_depth_niah_tasks
from gates.diag_beyond_native_131k import _find_needle_blocks, _load_corpus, _run_prefill_and_eval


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


def _load_wikitext2_calibration(tok: Any, *, total_tokens: int = 8192, seq_len: int = 256) -> tuple[torch.Tensor, str, str]:
    """Load strictly disjoint WikiText-2 train calibration chunks [N_seq, seq_len]."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    parts: list[str] = []
    chars = 0
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if len(txt) > 80:
            parts.append(txt)
            chars += len(txt)
        if chars >= max(total_tokens * 8, 120_000):
            break
    joined = "\n\n".join(parts)
    sha = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    ids = tok.encode(joined, add_special_tokens=False)
    n_seq = total_tokens // seq_len
    if len(ids) < n_seq * seq_len:
        raise RuntimeError(f"WikiText-2 calibration too short: {len(ids)} < {n_seq * seq_len}")
    mat = torch.tensor(ids[: n_seq * seq_len], dtype=torch.long).view(n_seq, seq_len)
    return mat, "hf:Salesforce/wikitext:wikitext-2-raw-v1:train", sha


def _build_pg19_eval_blocks(tok: Any, book_text: str, *, n_blocks: int = 16, seq_len: int = 256) -> torch.Tensor:
    """Slice held-out PG-19 validation prose (strictly disjoint from WikiText-2 calibration) for PPL."""
    # Start 50k chars into PG-19 validation so it never overlaps any header boilerplate
    ids = tok.encode(book_text[50_000:180_000], add_special_tokens=False)
    need = n_blocks * seq_len
    if len(ids) < need:
        raise RuntimeError(f"PG-19 eval slice too short: {len(ids)} < {need}")
    return torch.tensor(ids[:need], dtype=torch.long).view(n_blocks, seq_len)


@torch.inference_mode()
def _eval_lm_ce_ppl(model: Any, eval_ids: torch.Tensor, dev: torch.device) -> dict[str, float]:
    losses: list[float] = []
    for i in range(eval_ids.shape[0]):
        x = eval_ids[i : i + 1].to(dev)
        logits = model(input_ids=x, use_cache=False).logits.float()
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        losses.append(float(loss.item()))
    ce = sum(losses) / max(len(losses), 1)
    return {"ce": round(ce, 5), "ppl": round(math.exp(min(ce, 20.0)), 4), "n_tokens": int(eval_ids.numel())}


def _load_arc_easy_eval(n_items: int = 100) -> tuple[list[dict[str, Any]], str]:
    """Load real ARC-Easy validation multiple-choice questions for OOD reasoning sanity check."""
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
    items: list[dict[str, Any]] = []
    for row in ds:
        q = str(row["question"]).strip()
        ch = row["choices"]
        labels = list(ch["label"])
        texts = list(ch["text"])
        ans_key = str(row["answerKey"]).strip()
        if ans_key not in labels or len(texts) < 2:
            continue
        items.append({"question": q, "choices": texts, "answer_idx": labels.index(ans_key)})
        if len(items) >= n_items:
            break
    return items, f"hf:allenai/ai2_arc:ARC-Easy:validation:n={len(items)}"


@torch.inference_mode()
def _eval_arc_mc(model: Any, tok: Any, items: list[dict[str, Any]], dev: torch.device) -> dict[str, Any]:
    """Zero-shot length-normalized conditional log-likelihood accuracy on ARC-Easy."""
    correct = 0
    for it in items:
        prefix = f"Question: {it['question']}\nAnswer:"
        pref_ids = tok.encode(prefix, add_special_tokens=True)
        best_idx = 0
        best_score = float("-inf")
        for ci, choice in enumerate(it["choices"]):
            c_ids = tok.encode(" " + choice.strip(), add_special_tokens=False)
            if not c_ids:
                continue
            full = torch.tensor([pref_ids + c_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=full, use_cache=False).logits.float()
            # Log-prob of choice tokens conditioned on prefix
            start = len(pref_ids) - 1
            end = len(pref_ids) + len(c_ids) - 1
            logp = F.log_softmax(logits[0, start:end, :], dim=-1)
            tgt = full[0, len(pref_ids) :]
            tok_lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
            score = float(tok_lp.mean().item())
            if score > best_score:
                best_score = score
                best_idx = ci
        if best_idx == it["answer_idx"]:
            correct += 1
    n = max(len(items), 1)
    return {"correct": correct, "n": len(items), "acc": round(correct / n, 4)}


def _snapshot_o_proj(model: Any) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]]:
    snap: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
    for li, layer in enumerate(get_transformer_layers(model)):
        o_proj = get_output_projection(get_attention_module(layer))
        if isinstance(o_proj, torch.nn.Linear):
            snap[li] = (
                o_proj.weight.detach().cpu().clone(),
                o_proj.bias.detach().cpu().clone() if o_proj.bias is not None else None,
            )
    return snap


def _restore_o_proj(model: Any, snap: dict[int, tuple[torch.Tensor, torch.Tensor | None]]) -> None:
    with torch.no_grad():
        for li, layer in enumerate(get_transformer_layers(model)):
            if li not in snap:
                continue
            o_proj = get_output_projection(get_attention_module(layer))
            if isinstance(o_proj, torch.nn.Linear):
                w, b = snap[li]
                o_proj.weight.copy_(w.to(device=o_proj.weight.device, dtype=o_proj.weight.dtype))
                if b is not None and o_proj.bias is not None:
                    o_proj.bias.copy_(b.to(device=o_proj.bias.device, dtype=o_proj.bias.dtype))


def _total_kv_heads(model: Any, head_dim: int) -> int:
    tot = 0
    for layer in get_transformer_layers(model):
        attn = get_attention_module(layer)
        k_proj = getattr(attn, "k_proj", None)
        if k_proj is not None and hasattr(k_proj, "out_features"):
            tot += int(k_proj.out_features) // head_dim
    return tot


def _eval_16k_suite(
    model: Any,
    tok: Any,
    tasks_16k: dict[str, list[dict[str, Any]]],
    fcfg: FoldKVConfig,
    dev: torch.device,
    *,
    prefill_chunk: int = 256,
) -> dict[str, Any]:
    sel_tasks = ["niah_single", "niah_multikey", "qa_multidoc", "cwe_aggregation"]
    by_task: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for tname in sel_tasks:
        t_rows = []
        for it in tasks_16k[tname]:
            _clear(dev)
            r = _run_prefill_and_eval(
                model, tok, it, fcfg, task_name=tname, device=dev, prefill_chunk=prefill_chunk
            )
            t_rows.append(r)
            all_rows.append(r)
        by_task[tname] = {
            "mean_recall": round(sum(r["recall"] for r in t_rows) / len(t_rows), 4),
            "mean_prefill_sec": round(sum(r["prefill_sec"] for r in t_rows) / len(t_rows), 2),
            "rows": t_rows,
        }
    macro4 = sum(by_task[t]["mean_recall"] for t in sel_tasks) / 4.0
    ret_qa = sum(by_task[t]["mean_recall"] for t in sel_tasks[:3]) / 3.0
    mean_pre = sum(r["prefill_sec"] for r in all_rows) / len(all_rows)
    return {
        "config": fcfg.to_dict(),
        "macro_all4": round(macro4, 4),
        "ret_qa_macro": round(ret_qa, 4),
        "mean_prefill_sec": round(mean_pre, 2),
        "mean_prefill_tok_s": round(16384.0 / max(mean_pre, 1e-6), 1),
        "max_vram_mib": round(max(r["peak_vram_mib"] for r in all_rows), 1),
        "by_task": by_task,
    }


def _eval_long_varied_depth(
    model: Any,
    tok: Any,
    tasks_long: list[dict[str, Any]],
    locs_long: list[dict[str, Any]],
    fcfg: FoldKVConfig,
    dev: torch.device,
    *,
    hist_len: int,
    prefill_chunk: int = 256,
    label: str = "",
) -> dict[str, Any]:
    rows = []
    for ti, it in enumerate(tasks_long):
        _clear(dev)
        r = _run_prefill_and_eval(
            model, tok, it, fcfg, task_name="niah_single", device=dev,
            prefill_chunk=prefill_chunk, record_target_ranks=locs_long[ti]["target_block_ids"],
        )
        r["target_depth_frac"] = it["target_depth_frac"]
        rows.append(r)
        rs = r.get("rank_summary", {})
        print(
            f"  [{label} {hist_len}] d={it['target_depth_frac']:.2f}: exact={r['exact']} pred={r['pred']!r} "
            f"ans={r['targets']} pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms "
            f"vram={r['peak_vram_mib']:.0f}MiB hit={rs.get('mean_layer_head_hit_frac',0):.2f} "
            f"(top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)})",
            flush=True,
        )
    mp = sum(x["prefill_sec"] for x in rows) / len(rows)
    return {
        "config": fcfg.to_dict(),
        "exact_count": sum(1 for x in rows if x["exact"]),
        "n_trials": len(rows),
        "mean_recall": round(sum(x["recall"] for x in rows) / len(rows), 4),
        "mean_prefill_sec": round(mp, 3),
        "mean_prefill_tok_s": round(hist_len / max(mp, 1e-6), 2),
        "mean_ttft_ms": round(sum(x["ttft_ms"] for x in rows) / len(rows), 2),
        "mean_decode_tok_s": round(sum(x["decode_tok_s"] for x in rows) / len(rows), 2),
        "max_vram_mib": round(max(x["peak_vram_mib"] for x in rows), 2),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--corpus", default="/content/pg19_val.txt")
    ap.add_argument("--out", default="/content/bench_full_stack_unified_v08.json")
    ap.add_argument("--hist-len", type=int, default=131072)
    ap.add_argument("--depths", default="0.20,0.50,0.80")
    ap.add_argument("--cal-tokens", type=int, default=8192)
    ap.add_argument("--arc-n", type=int, default=100)
    ap.add_argument("--cut-ratio", type=float, default=0.25)
    ap.add_argument("--compact-frac", type=float, default=0.28, help="Fraction of middle layers losing 1 GQA KV group")
    ap.add_argument("--offload-cold", action="store_true", help="Offload 3-bit cold blocks to CPU (e.g. 4B on 15 GiB T4)")
    ap.add_argument("--skip-16k", action="store_true")
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    depths = tuple(float(x.strip()) for x in args.depths.split(",") if x.strip())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    locked_sha = _git_head()
    print(f"=== Path A Unified Full-Stack Suite on {gpu_name} ({args.model}, {args.dtype}, sha={locked_sha[:10]}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    spec = inspect_model(model, block_size=32)
    params_before = sum(p.numel() for p in model.parameters())
    kv_heads_before = _total_kv_heads(model, spec.head_dim)
    native_pos = int(getattr(model.config, "max_position_embeddings", 32768))

    book_text, book_src, book_sha = _load_corpus(args.corpus, min_chars=2_500_000)
    if book_src == "synthetic_fallback" and not args.allow_synthetic_fallback:
        raise RuntimeError("Refusing silent synthetic_fallback corpus; pass a verified PG-19 file or --allow-synthetic-fallback.")
    cal_ids, cal_src, cal_sha = _load_wikitext2_calibration(tok, total_tokens=args.cal_tokens, seq_len=256)
    cal_tiny_ids = cal_ids[:3, :]  # 3 * 256 = 768 tokens (reproducing underdetermined tiny calibration!)
    pg19_eval_ids = _build_pg19_eval_blocks(tok, book_text, n_blocks=16, seq_len=256)
    arc_items, arc_src = _load_arc_easy_eval(n_items=args.arc_n)

    tasks_16k = (
        None
        if args.skip_16k
        else build_extended_ruler_tasks(tok, book_text, hist_len=16384, window_size=256, sink_tokens=4, n_per_task=2, seed=2027)
    )
    tasks_long = build_varied_depth_niah_tasks(
        tok, book_text, hist_len=args.hist_len, depths=depths, window_size=256, sink_tokens=4, seed=2028
    )
    locs_long = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in tasks_long]

    # Middle-band compaction targets (protecting early L0..L(L//3) lexical layers and late readout layers!)
    c_start = max(2, spec.num_layers // 3)
    c_count = max(2, int(round(spec.num_layers * args.compact_frac)))
    compact_layers = list(range(c_start, min(spec.num_layers - 2, c_start + c_count)))

    fcfg_long = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
        radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
        adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )
    fcfg_16k_light = FoldKVConfig(
        block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
        prefill_k_unfold=4, prefill_unfold_stride=1, keep_inactive_radars=False, cold_bits=3,
        radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
        seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
        adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
        decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=bool(args.offload_cold),
    )

    out_path = Path(args.out)
    report: dict[str, Any] = {
        "benchmark": "path_a_unified_full_stack_v08",
        "locked_sha": locked_sha,
        "model": args.model,
        "dtype": args.dtype,
        "device": gpu_name,
        "native_max_pos": native_pos,
        "calibration_source": cal_src,
        "calibration_sha256": cal_sha,
        "calibration_tokens_full": int(cal_ids.numel()),
        "calibration_tokens_tiny_control": int(cal_tiny_ids.numel()),
        "eval_pg19_source": book_src,
        "eval_pg19_sha256": book_sha,
        "eval_arc_source": arc_src,
        "params_before": params_before,
        "kv_heads_before": kv_heads_before,
        "compact_layers": compact_layers,
        "split_uv_cut_ratio": args.cut_ratio,
        "hist_len_long": args.hist_len,
        "depths": list(depths),
        "arms": {},
    }

    # --- ARM 0: Pristine Baseline ---
    print("\n=== ARM 0: Pristine Unmodified Model + v0.8 FoldKV ===", flush=True)
    _clear(dev)
    lm_0 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_0 = _eval_arc_mc(model, tok, arc_items, dev)
    print(f"  [Pristine] PG-19 PPL={lm_0['ppl']} (CE={lm_0['ce']}), ARC-Easy={arc_0['correct']}/{arc_0['n']} ({arc_0['acc']*100:.1f}%)", flush=True)
    arm0: dict[str, Any] = {"pg19_lm": lm_0, "arc_easy": arc_0}
    if tasks_16k is not None:
        arm0["eval_16k_lightpre4"] = _eval_16k_suite(model, tok, tasks_16k, fcfg_16k_light, dev)
        print(f"  [Pristine 16K lightpre4] macro4={arm0['eval_16k_lightpre4']['macro_all4']*100:.1f}% ret+qa={arm0['eval_16k_lightpre4']['ret_qa_macro']*100:.1f}% pre={arm0['eval_16k_lightpre4']['mean_prefill_sec']}s", flush=True)
    arm0["eval_long_131k"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_long, dev, hist_len=args.hist_len, label="Pristine"
    )
    report["arms"]["0_pristine"] = arm0
    out_path.write_text(json.dumps(report, indent=2))

    # --- Capture Pristine Targets (strictly on WikiText-2 train!) ---
    print(f"\n=== Anatomy Scan + Pristine o_proj Capture ({cal_ids.numel():,} WikiText-2 train tokens) ===", flush=True)
    _clear(dev)
    anat_rep = anatomy.scan(model, cal_ids[:8], block_size=32, batch_size=2, device=dev)
    pristine_full = heal.capture_pristine_targets(model, cal_ids, targets=("o_proj",), batch_size=4, device=dev)
    pristine_tiny = heal.PristineTargets(
        o_proj_outputs={li: y[: int(cal_tiny_ids.numel())].clone() for li, y in pristine_full.o_proj_outputs.items()},
        down_proj_outputs={},
        num_tokens=int(cal_tiny_ids.numel()),
    )

    # --- ARM 1: Structural Compression (Physical GQA Compaction + SplitUV Q/K), UNHEALED ---
    print(f"\n=== ARM 1: Physical GQA Compaction (layers={compact_layers}) + SplitUV ({args.cut_ratio}) UNHEALED ===", flush=True)
    comp_rep = optimize.fold_kv_groups_mean_bias(model, anat_rep, groups_per_layer=1, layers=compact_layers, compact=True)
    uv_rep = optimize.apply_split_uv_factoring(model, cut_ratio=args.cut_ratio, block_size=32)
    params_after = sum(p.numel() for p in model.parameters())
    kv_heads_after = _total_kv_heads(model, spec.head_dim)
    report["params_after"] = params_after
    report["param_reduction_pct"] = round(100.0 * (1.0 - params_after / params_before), 3)
    report["kv_heads_after"] = kv_heads_after
    report["kv_width_reduction_pct"] = round(100.0 * (1.0 - kv_heads_after / max(kv_heads_before, 1)), 3)
    report["compaction_report"] = comp_rep.to_dict()
    report["split_uv_report"] = uv_rep.to_dict()
    print(
        f"  Params: {params_before:,} -> {params_after:,} (-{report['param_reduction_pct']:.2f}%), "
        f"KV heads: {kv_heads_before} -> {kv_heads_after} (-{report['kv_width_reduction_pct']:.2f}%), "
        f"SplitUV Q/K cut={uv_rep.actual_reduction_frac*100:.2f}%",
        flush=True,
    )

    _clear(dev)
    lm_1 = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_1 = _eval_arc_mc(model, tok, arc_items, dev)
    print(f"  [Unhealed] PG-19 PPL={lm_1['ppl']} (CE={lm_1['ce']}), ARC-Easy={arc_1['correct']}/{arc_1['n']} ({arc_1['acc']*100:.1f}%)", flush=True)
    report["arms"]["1_compressed_unhealed"] = {"pg19_lm": lm_1, "arc_easy": arc_1}
    out_path.write_text(json.dumps(report, indent=2))

    # Save unhealed o_proj snapshot so Arm 2A and Arm 2B start from IDENTICAL unhealed weights!
    unhealed_o_snap = _snapshot_o_proj(model)

    # --- ARM 2A: Negative Calibration Control (Underdetermined 768 tokens) ---
    print(f"\n=== ARM 2A: Negative Control — Underdetermined {cal_tiny_ids.numel()}-Token Tuning Fork ===", flush=True)
    _clear(dev)
    tf_tiny = heal.heal_closed_form_tuning_fork(model, cal_tiny_ids, pristine_tiny, ridge_alpha=0.05, batch_size=2, device=dev)
    lm_2a = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_2a = _eval_arc_mc(model, tok, arc_items, dev)
    print(
        f"  [Tiny 768-tok Heal] o_proj err {tf_tiny.mean_o_proj_err_before:.4f}->{tf_tiny.mean_o_proj_err_after:.4f}, "
        f"PG-19 PPL={lm_2a['ppl']} (CE={lm_2a['ce']}), ARC-Easy={arc_2a['correct']}/{arc_2a['n']} ({arc_2a['acc']*100:.1f}%)",
        flush=True,
    )
    report["arms"]["2a_healed_tiny_768tok_control"] = {
        "tuning_fork": tf_tiny.to_dict(),
        "pg19_lm": lm_2a,
        "arc_easy": arc_2a,
    }
    del pristine_tiny
    out_path.write_text(json.dumps(report, indent=2))

    # --- ARM 2B: Full-Rank 8,192-Token Zero-Backprop Tuning Fork + Full v0.8 FoldKV Stack ---
    print(f"\n=== ARM 2B: Proper Full-Rank {cal_ids.numel():,}-Token Tuning Fork + v0.8 FoldKV Full Stack ===", flush=True)
    _restore_o_proj(model, unhealed_o_snap)
    del unhealed_o_snap
    _clear(dev)
    tf_full = heal.heal_closed_form_tuning_fork(model, cal_ids, pristine_full, ridge_alpha=0.05, batch_size=4, device=dev)
    del pristine_full
    _clear(dev)

    lm_2b = _eval_lm_ce_ppl(model, pg19_eval_ids, dev)
    arc_2b = _eval_arc_mc(model, tok, arc_items, dev)
    print(
        f"  [Full-Rank 8K Heal] o_proj err {tf_full.mean_o_proj_err_before:.4f}->{tf_full.mean_o_proj_err_after:.4f} "
        f"({tf_full.elapsed_seconds:.1f}s), PG-19 PPL={lm_2b['ppl']} (CE={lm_2b['ce']}), "
        f"ARC-Easy={arc_2b['correct']}/{arc_2b['n']} ({arc_2b['acc']*100:.1f}%)",
        flush=True,
    )
    arm2b: dict[str, Any] = {"tuning_fork": tf_full.to_dict(), "pg19_lm": lm_2b, "arc_easy": arc_2b}

    if tasks_16k is not None:
        arm2b["eval_16k_lightpre4"] = _eval_16k_suite(model, tok, tasks_16k, fcfg_16k_light, dev)
        print(f"  [Full-Stack 16K lightpre4] macro4={arm2b['eval_16k_lightpre4']['macro_all4']*100:.1f}% ret+qa={arm2b['eval_16k_lightpre4']['ret_qa_macro']*100:.1f}% pre={arm2b['eval_16k_lightpre4']['mean_prefill_sec']}s", flush=True)

    arm2b["eval_long_131k"] = _eval_long_varied_depth(
        model, tok, tasks_long, locs_long, fcfg_long, dev, hist_len=args.hist_len, label="FullStack"
    )

    # LivingCache SHA-256 exact 0.0 logits round-trip on the compressed+factored+healed model!
    # Use 1,024 tokens (23 archived blocks/layer > k_unfold=16) to exercise real synchronized zscore selection!
    _clear(dev)
    probe_ids = pg19_eval_ids[:5].reshape(1, -1).to(dev)  # 1,280 tokens
    with attach_fold_memory(model, fcfg_long) as fc_live:
        with torch.inference_mode():
            with fc_live.bulk_prefill():
                for c0 in range(0, 1024, 256):
                    model(input_ids=probe_ids[:, c0 : c0 + 256], past_key_values=fc_live, use_cache=True)
            with tempfile.TemporaryDirectory() as td:
                lpath, sha = LivingCache.save(fc_live, Path(td) / "full_stack_v08.lcache")
                fc_rel = LivingCache.load(lpath, device=dev, verify=True)
                file_mib = round(lpath.stat().st_size / (1024.0**2), 3)
            archived_saved = int(fc_live.memory_stats()["archived_blocks_per_layer"])
            out_live = model(input_ids=probe_ids[:, 1024:1040], past_key_values=fc_live, use_cache=True).logits
    with attach_fold_memory(model, fc_rel):
        with torch.inference_mode():
            out_rel = model(input_ids=probe_ids[:, 1024:1040], past_key_values=fc_rel, use_cache=True).logits
    lc_max_diff = float((out_live - out_rel).abs().max().item())
    arm2b["living_cache_roundtrip"] = {
        "seq_len_saved": 1024,
        "archived_blocks_per_layer": archived_saved,
        "file_mib": file_mib,
        "sha256_prefix": sha[:16],
        "resume_max_logit_diff": lc_max_diff,
        "exact_zero_drift": lc_max_diff == 0.0,
    }
    print(f"  [Full-Stack LivingCache SHA-256 Round-Trip] max_logit_diff={lc_max_diff:.3e}, file={file_mib}MiB", flush=True)

    report["arms"]["2b_healed_fullrank_8192tok_full_stack"] = arm2b
    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Path A unified full-stack report to {out_path} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
