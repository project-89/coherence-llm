#!/usr/bin/env python3
"""v0.7 Sub-Block Radar, Un-Chopped Bulk Speed, Varied-Depth 131K, & Larger-Model Benchmark Suite.

Addresses all three scientific next steps from v0.6 + Astra R2 provenance completeness:
  1. Varied-Depth 131,072 (4.0x native) Evaluation (`depths = [0.20, 0.50, 0.80]`, `n=3`):
     - Tests `radar_subblocks=4` (8-token sub-centroids inside 32-token blocks, 4x higher SNR)
       with `unit_centered` vs `none`, `rebase_sync_heads`, `decode_lock_chart`, and un-chopped
       fast bulk `prefill_k_unfold=0` (+ vectorized batch archiving).
     - Logs FULL config dicts, `locked_sha`, per-depth target block IDs, and fixed question-end `rank_summary`.
  2. 16K 4-Task Light-Prefill & Sub-Block Check:
     - Tests `prefill_k_unfold=0` (un-chopped fast!) vs `prefill_k_unfold=4` (light cross-document lookup!)
       vs `prefill_k_unfold=None` (full unfold), plus `radar_subblocks=4` across all 4 tasks
       (`niah_single`, `niah_multikey`, `qa_multidoc`, `cwe_aggregation`).
  3. Optional Frontier Push (196,608 [6.0x] & 262,144 [8.0x]) if any non-oracle 131K arm hits 3/3 (100%).
  4. Larger-Model Support (`--model Qwen/Qwen3-4B-Base` or `Qwen/Qwen3-8B-Base`, `--dtype bfloat16/float16`).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coherence_llm.memory import FoldKVConfig
from gates.bench_ruler_extended_prod import build_extended_ruler_tasks
from gates.diag_beyond_native_131k import _find_needle_blocks, _load_corpus, _run_prefill_and_eval


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build_varied_depth_niah_tasks(
    tok: Any,
    book_text: str,
    *,
    hist_len: int,
    depths: tuple[float, ...] = (0.20, 0.50, 0.80),
    window_size: int = 256,
    sink_tokens: int = 4,
    seed: int = 2028,
) -> list[dict[str, Any]]:
    """Construct exact-length NIAH tasks with needles placed at distinct depth fractions (e.g. 20%, 50%, 80%)."""
    rng = random.Random(seed)
    bos = [tok.bos_token_id] if getattr(tok, "bos_token_id", None) is not None else []
    filler_ids = tok.encode(book_text, add_special_tokens=False)
    while len(filler_ids) < hist_len + 4096:
        filler_ids = filler_ids + filler_ids

    keys = ["amber-wolf", "cobalt-heron", "crimson-lynx", "jade-falcon", "ochre-otter", "silver-marten"]
    items: list[dict[str, Any]] = []
    usable_lo = sink_tokens + 64
    usable_hi = hist_len - window_size - 96

    for idx, depth in enumerate(depths):
        key = keys[idx % len(keys)]
        ans = f"{rng.randint(1000000, 9999999)}"
        needle_str = f"\nOne of the special magic numbers for {key} is: {ans}.\n"
        needle_ids = tok.encode(needle_str, add_special_tokens=False)
        q_str = (
            f"\nQuestion: What is the special magic number for {key} mentioned in the provided text?\n"
            f"Answer: The special magic number for {key} mentioned in the provided text is: "
        )
        q_ids = tok.encode(q_str, add_special_tokens=False)

        offset = (idx * 7919 + seed * 31) % max(1, len(filler_ids) - hist_len - 512)
        base_len = hist_len - len(bos) - len(needle_ids)
        base = list(filler_ids[offset : offset + base_len])
        ins_pos = int(round(hist_len * float(depth))) - len(bos)
        ins_pos = max(usable_lo - len(bos), min(usable_hi - len(bos), ins_pos))
        hist_ids = list(bos) + base[:ins_pos] + needle_ids + base[ins_pos:]
        assert len(hist_ids) == hist_len, f"Expected {hist_len}, got {len(hist_ids)}"
        items.append(
            {
                "idx": idx,
                "target_depth_frac": float(depth),
                "key": key,
                "hist_ids": hist_ids,
                "q_ids": q_ids,
                "targets": [ans],
                "max_new_tokens": 12,
                "target_slot": idx,
            }
        )
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--out", default="/content/bench_v07_results.json")
    ap.add_argument("--phase", default="all", choices=("all", "bench16k", "depth131k", "frontier"))
    ap.add_argument("--depths", default="0.20,0.50,0.80")
    ap.add_argument("--hist-len", type=int, default=131072)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--n-16k", type=int, default=2)
    args = ap.parse_args()

    depths = tuple(float(x.strip()) for x in args.depths.split(",") if x.strip())
    if not depths:
        raise ValueError("--depths must provide at least one depth fraction in (0, 1)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    locked_sha = _git_head()
    print(f"=== v0.7 Sub-Block Radar & Un-Chopped Bulk Speed Suite on {gpu_name} ({args.model}, {args.dtype}, sha={locked_sha[:10]}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    native_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    book_text, book_src, book_sha = _load_corpus(args.corpus, min_chars=2_500_000)
    print(f"Loaded {book_src} ({len(book_text):,} chars, sha256={book_sha[:16]}...), native_pos={native_pos}", flush=True)

    out_path = Path(args.out)
    report: dict[str, Any] = {
        "benchmark": "v07_subblock_and_bulk_speed",
        "locked_sha": locked_sha,
        "model": args.model,
        "dtype": args.dtype,
        "device": gpu_name,
        "native_max_pos": native_pos,
        "book_source": book_src,
        "book_sha256": book_sha,
        "prefill_chunk": args.prefill_chunk,
        "seed": args.seed,
        "seed_16k": 2027,
        "depths": list(depths),
        "hist_len_long": args.hist_len,
        "phase_16k": {},
        "phase_long_varied_depth": {},
        "phase_frontier": {},
    }

    if args.phase in ("all", "bench16k"):
        print("\n--- Phase A: 16K 4-Task (Un-Chopped k=0 vs Light k=4 vs Full + Sub-Block M=4) ---", flush=True)
        tasks_16k = build_extended_ruler_tasks(
            tok, book_text, hist_len=16384, window_size=256, sink_tokens=4, n_per_task=args.n_16k, seed=2027
        )
        sel_tasks = ["niah_single", "niah_multikey", "qa_multidoc", "cwe_aggregation"]
        arms_16k: list[tuple[str, FoldKVConfig]] = [
            (
                "v07_dense2_fastpre0_sub4_std05_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.5,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
            ),
            (
                "v07_dense2_lightpre4_depth_sub4_std04_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=4, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v07_dense2_fullunfold_depth_sub4_std04_adapt48",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=None, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
        ]
        for aname, fcfg in arms_16k:
            by_task: dict[str, Any] = {}
            all_rows = []
            for tname in sel_tasks:
                t_rows = []
                for it in tasks_16k[tname]:
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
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
            report["phase_16k"][aname] = {
                "config": fcfg.to_dict(),
                "macro_all4": round(macro4, 4),
                "ret_qa_macro": round(ret_qa, 4),
                "mean_prefill_sec": round(mean_pre, 2),
                "mean_prefill_tok_s": round(16384.0 / max(mean_pre, 1e-6), 1),
                "max_vram_mib": round(max_vram, 1),
                "by_task": by_task,
            }
            print(
                f"  [16K] {aname}: macro4={macro4*100:.1f}% ret+qa={ret_qa*100:.1f}% "
                f"(s1={by_task['niah_single']['mean_recall']*100:.0f}%, mk={by_task['niah_multikey']['mean_recall']*100:.0f}%, "
                f"qa={by_task['qa_multidoc']['mean_recall']*100:.0f}%, cwe={by_task['cwe_aggregation']['mean_recall']*100:.0f}%) "
                f"pre={mean_pre:.2f}s ({16384.0/max(mean_pre,1e-6):.0f} t/s) vram={max_vram:.0f}MiB",
                flush=True,
            )
            out_path.write_text(json.dumps(report, indent=2))

    if args.phase in ("all", "depth131k", "frontier"):
        L_long = int(args.hist_len)
        print(f"\n--- Phase B: Varied-Depth {L_long:,} ({L_long/max(1,native_pos):.1f}x Native) Sub-Block & Bulk Speed ---", flush=True)
        tasks_long = build_varied_depth_niah_tasks(
            tok, book_text, hist_len=L_long, depths=depths, window_size=256, sink_tokens=4, seed=args.seed
        )
        locs_long = [
            _find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32)
            for it in tasks_long
        ]
        report["long_needle_locs"] = [
            {**loc, "target_depth_frac": it["target_depth_frac"], "key": it["key"]}
            for loc, it in zip(locs_long, tasks_long)
        ]
        print(
            "Needle blocks by depth:",
            [(it["target_depth_frac"], loc["target_block_ids"]) for it, loc in zip(tasks_long, locs_long)],
            flush=True,
        )

        arms_long: list[tuple[str, FoldKVConfig]] = [
            (
                "v07_sub1_unitcent_sync_lock_adapt48_fastpre0",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=1,
                    seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
            ),
            (
                "v07_sub4_unitcent_sync_lock_adapt48_fastpre0",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
            ),
            (
                "v07_sub4_none_sync_lock_adapt48_fastpre0",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="none", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
            ),
            (
                "v07_sub4_unitcent_nosync_lock_adapt48_fastpre0",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, dense_rope_mode="raw",
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=False, decode_lock_chart=True, decode_lock_steps=16,
                    offload_cold_to_cpu=False,
                ),
            ),
        ]

        best_arm: tuple[str, FoldKVConfig] | None = None
        if args.phase == "frontier":
            best_arm = arms_long[1]  # Default frontier candidate: sub4 + unit_centered + sync + lock + adapt48
        else:
            for aname, fcfg in arms_long:
                rows = []
                for ti, it in enumerate(tasks_long):
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    t_blks = locs_long[ti]["target_block_ids"]
                    r = _run_prefill_and_eval(
                        model, tok, it, fcfg, task_name="niah_single", device=dev,
                        prefill_chunk=args.prefill_chunk, record_target_ranks=t_blks,
                    )
                    r["target_depth_frac"] = it["target_depth_frac"]
                    rows.append(r)
                    rs = r.get("rank_summary", {})
                    print(
                        f"  [{L_long}] {aname} d={it['target_depth_frac']:.2f}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                        f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms dec={r['decode_tok_s']}t/s "
                        f"vram={r['peak_vram_mib']:.0f}MiB hit={rs.get('mean_layer_head_hit_frac',0):.2f} "
                        f"(top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)}, "
                        f"top48L={rs.get('layers_with_any_top48_hit',0)}/{rs.get('total_folded_layers',0)})",
                        flush=True,
                    )
                    n_ex = sum(1 for x in rows if x["exact"])
                    mean_p = sum(x["prefill_sec"] for x in rows) / len(rows)
                    report["phase_long_varied_depth"][aname] = {
                        "config": fcfg.to_dict(),
                        "exact_count": n_ex,
                        "n_trials": len(rows),
                        "mean_recall": round(sum(x["recall"] for x in rows) / len(rows), 4),
                        "mean_prefill_sec": round(mean_p, 3),
                        "mean_prefill_tok_s": round(L_long / max(mean_p, 1e-6), 2),
                        "mean_ttft_ms": round(sum(x["ttft_ms"] for x in rows) / len(rows), 2),
                        "mean_decode_tok_s": round(sum(x["decode_tok_s"] for x in rows) / len(rows), 2),
                        "max_vram_mib": round(max(x["peak_vram_mib"] for x in rows), 2),
                        "rows": rows,
                    }
                    out_path.write_text(json.dumps(report, indent=2))
                if rows and sum(1 for x in rows if x["exact"]) == len(rows) and best_arm is None:
                    best_arm = (aname, fcfg)

        # Phase C: Frontier Push to 196,608 (6.0x) & 262,144 (8.0x) if any arm clears 100% across ALL varied depths!
        if args.phase in ("all", "frontier") and best_arm is not None and L_long <= 131072:
            win_name, win_cfg = best_arm
            print(f"\n--- Phase C: Frontier Push ({win_name}) at 196,608 & 262,144 ---", flush=True)
            for L_f in (196608, 262144):
                t_f = build_varied_depth_niah_tasks(
                    tok, book_text, hist_len=L_f, depths=(0.25, 0.75), window_size=256, sink_tokens=4, seed=args.seed + 7
                )
                locs_f = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in t_f]
                rows_f = []
                for ti, it in enumerate(t_f):
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    r = _run_prefill_and_eval(
                        model, tok, it, win_cfg, task_name="niah_single", device=dev,
                        prefill_chunk=args.prefill_chunk, record_target_ranks=locs_f[ti]["target_block_ids"],
                    )
                    r["target_depth_frac"] = it["target_depth_frac"]
                    rows_f.append(r)
                    rs = r.get("rank_summary", {})
                    print(
                        f"  [{L_f}] {win_name} d={it['target_depth_frac']:.2f}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                        f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms vram={r['peak_vram_mib']:.0f}MiB "
                        f"top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)}",
                        flush=True,
                    )
                mp_f = sum(x["prefill_sec"] for x in rows_f) / len(rows_f)
                report["phase_frontier"][f"{win_name}_{L_f}"] = {
                    "arm": win_name,
                    "config": win_cfg.to_dict(),
                    "hist_len": L_f,
                    "exact_count": sum(1 for x in rows_f if x["exact"]),
                    "n_trials": len(rows_f),
                    "mean_recall": round(sum(x["recall"] for x in rows_f) / len(rows_f), 4),
                    "mean_prefill_sec": round(mp_f, 3),
                    "mean_prefill_tok_s": round(L_f / max(mp_f, 1e-6), 2),
                    "max_vram_mib": round(max(x["peak_vram_mib"] for x in rows_f), 2),
                    "rows": rows_f,
                }
                out_path.write_text(json.dumps(report, indent=2))

    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved v0.7 report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
