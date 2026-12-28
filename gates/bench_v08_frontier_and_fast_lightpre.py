#!/usr/bin/env python3
"""Path B — v0.8 Fast Un-Chopped Light-Prefill (16K) & Z-Score / Centered-IVF Frontier (196K–262K).

Directly tests both pure-memory frontier upgrades on locked Qwen/Qwen3-1.7B-Base (PG-19 validation,
exact apples-to-apples with v0.6/v0.7 T4 receipts):
  1. Phase 1 (`16K` 4-task, seed=2027):
     - Un-chopped `prefill_k_unfold=4` (`stride=1` & `stride=4`) inside `bulk_prefill()` vs v0.7's
       chopped `93.55 s` (targeting ~3-6x prefill speedup while preserving 75% macro / 91.7% Ret+QA!).
  2. Phase 2 (`196,608 [6.0x native]`, depths=[0.25, 0.75], seed=2035):
     - Isolates `rebase_sync_mode="zscore"` (dimensionless per-KV-head SNR fusion) vs `nosync` vs
       unit-centered sub-block `SphericalIVFIndex` (`index_mode="ivf"`, `ivf_clusters=64`, `ivf_nprobe=12`),
       all with `dense_first_layers=0` (flat O(1) throughput & zero raw-RoPE collapse!).
  3. Phase 3 (`262,144 [8.0x native]`, depths=[0.25, 0.75]):
     - Automatically pushes the best 196K arm (if >=1/2 exact, or top `zscore` arm) to 8.0x native!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coherence_llm.memory import FoldKVConfig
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--corpus", default="/content/pg19_val.txt")
    ap.add_argument("--out", default="/content/bench_v08_frontier_and_fast_lightpre_t4.json")
    ap.add_argument("--phase", default="all", choices=("all", "bench16k", "frontier"))
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--allow-synthetic-fallback", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    locked_sha = _git_head()
    print(f"=== Path B v0.8 Fast Light-Prefill & Frontier Suite on {gpu_name} ({args.model}, sha={locked_sha[:10]}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    native_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    book_text, book_src, book_sha = _load_corpus(args.corpus, min_chars=2_500_000)
    if book_src == "synthetic_fallback" and not args.allow_synthetic_fallback:
        raise RuntimeError("Refusing silent synthetic_fallback corpus; pass a verified PG-19 file or --allow-synthetic-fallback.")

    out_path = Path(args.out)
    report: dict[str, Any] = {
        "benchmark": "path_b_v08_frontier_and_fast_lightpre",
        "locked_sha": locked_sha,
        "model": args.model,
        "dtype": args.dtype,
        "device": gpu_name,
        "native_max_pos": native_pos,
        "book_source": book_src,
        "book_sha256": book_sha,
        "prefill_chunk": args.prefill_chunk,
        "seed_16k": 2027,
        "seed_frontier_196k": 2035,
        "seed_frontier_262k": 2036,
        "phase_16k": {},
        "phase_196k": {},
        "phase_262k": {},
    }

    if args.phase in ("all", "bench16k"):
        print("\n--- Phase 1: 16K 4-Task Un-Chopped Light-Prefill (stride=1 vs stride=4 vs zscore) ---", flush=True)
        tasks_16k = build_extended_ruler_tasks(
            tok, book_text, hist_len=16384, window_size=256, sink_tokens=4, n_per_task=2, seed=2027
        )
        sel_tasks = ["niah_single", "niah_multikey", "qa_multidoc", "cwe_aggregation"]
        arms_16k = [
            (
                "v08_unchopped_lightpre4_stride1_depth_sub4",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=4, prefill_unfold_stride=1, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v08_unchopped_lightpre4_stride4_depth_sub4",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=4, prefill_unfold_stride=4, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="depth_adaptive_ir", radar_center_bath="none", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.4,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v08_lightpre4_stride1_zscore_unitcent_sub4",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=4, prefill_unfold_stride=1, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=2, adaptive_k_max=48, adaptive_k_temp=0.5,
                    adaptive_k_calibrate="std", adaptive_k_prefill=False, rebase_positions=True,
                    rebase_sync_heads=True, rebase_sync_mode="zscore",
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
                    _clear(dev)
                    r = _run_prefill_and_eval(
                        model, tok, it, fcfg, task_name=tname, device=dev, prefill_chunk=args.prefill_chunk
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

    if args.phase in ("all", "frontier"):
        print("\n--- Phase 2: 196,608 (6.0x Native) Z-Score Head Fusion & Centered Sub-Block IVF ---", flush=True)
        tasks_196 = build_varied_depth_niah_tasks(
            tok, book_text, hist_len=196608, depths=(0.25, 0.75), window_size=256, sink_tokens=4, seed=2035
        )
        locs_196 = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in tasks_196]
        report["needle_locs_196k"] = [{**loc, "target_depth_frac": it["target_depth_frac"], "key": it["key"]} for loc, it in zip(locs_196, tasks_196)]

        arms_196 = [
            (
                "v08_sub4_dense0_zscore_flat",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=0,
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v08_sub4_dense0_zscore_ivf64p12",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=0,
                    index_mode="ivf", ivf_clusters=64, ivf_nprobe=12,
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
            (
                "v08_sub4_dense0_nosync_flat",
                FoldKVConfig(
                    block_size=32, sink_tokens=4, window_size=256, k_unfold=16,
                    prefill_k_unfold=0, keep_inactive_radars=False, cold_bits=3,
                    radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
                    seam_halo=8, dense_first_layers=0,
                    adaptive_k_max=48, adaptive_k_temp=0.5, adaptive_k_calibrate="std", adaptive_k_prefill=False,
                    rebase_positions=True, rebase_sync_heads=False,
                    decode_lock_chart=True, decode_lock_steps=16, offload_cold_to_cpu=False,
                ),
            ),
        ]

        best_196: tuple[int, float, str, FoldKVConfig] | None = None
        for aname, fcfg in arms_196:
            rows = []
            for ti, it in enumerate(tasks_196):
                _clear(dev)
                r = _run_prefill_and_eval(
                    model, tok, it, fcfg, task_name="niah_single", device=dev,
                    prefill_chunk=args.prefill_chunk, record_target_ranks=locs_196[ti]["target_block_ids"],
                )
                r["target_depth_frac"] = it["target_depth_frac"]
                rows.append(r)
                rs = r.get("rank_summary", {})
                print(
                    f"  [196608] {aname} d={it['target_depth_frac']:.2f}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                    f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms dec={r['decode_tok_s']}t/s "
                    f"vram={r['peak_vram_mib']:.0f}MiB hit={rs.get('mean_layer_head_hit_frac',0):.2f} "
                    f"(top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)}, "
                    f"top48L={rs.get('layers_with_any_top48_hit',0)}/{rs.get('total_folded_layers',0)})",
                    flush=True,
                )
            n_ex = sum(1 for x in rows if x["exact"])
            mean_hit = sum(r.get("rank_summary", {}).get("mean_layer_head_hit_frac", 0.0) for r in rows) / len(rows)
            mp = sum(x["prefill_sec"] for x in rows) / len(rows)
            report["phase_196k"][aname] = {
                "config": fcfg.to_dict(),
                "exact_count": n_ex,
                "n_trials": len(rows),
                "mean_recall": round(sum(x["recall"] for x in rows) / len(rows), 4),
                "mean_prefill_sec": round(mp, 3),
                "mean_prefill_tok_s": round(196608.0 / max(mp, 1e-6), 2),
                "mean_ttft_ms": round(sum(x["ttft_ms"] for x in rows) / len(rows), 2),
                "mean_decode_tok_s": round(sum(x["decode_tok_s"] for x in rows) / len(rows), 2),
                "max_vram_mib": round(max(x["peak_vram_mib"] for x in rows), 2),
                "rows": rows,
            }
            out_path.write_text(json.dumps(report, indent=2))
            cand = (n_ex, mean_hit, aname, fcfg)
            if best_196 is None or (cand[0], cand[1]) > (best_196[0], best_196[1]):
                best_196 = cand

        # Phase 3: Push best dense0 arm to 262,144 (8.0x Native) — fits comfortably on 15 GiB T4 with dense0!
        if best_196 is not None:
            _, _, wname, wcfg = best_196
            print(f"\n--- Phase 3: Frontier Push ({wname}) to 262,144 (8.0x Native) ---", flush=True)
            tasks_262 = build_varied_depth_niah_tasks(
                tok, book_text, hist_len=262144, depths=(0.25, 0.75), window_size=256, sink_tokens=4, seed=2036
            )
            locs_262 = [_find_needle_blocks(it["hist_ids"], it["targets"][0], tok, sink_tokens=4, block_size=32) for it in tasks_262]
            report["needle_locs_262k"] = [{**loc, "target_depth_frac": it["target_depth_frac"], "key": it["key"]} for loc, it in zip(locs_262, tasks_262)]
            rows_262 = []
            for ti, it in enumerate(tasks_262):
                _clear(dev)
                r = _run_prefill_and_eval(
                    model, tok, it, wcfg, task_name="niah_single", device=dev,
                    prefill_chunk=args.prefill_chunk, record_target_ranks=locs_262[ti]["target_block_ids"],
                )
                r["target_depth_frac"] = it["target_depth_frac"]
                rows_262.append(r)
                rs = r.get("rank_summary", {})
                print(
                    f"  [262144] {wname} d={it['target_depth_frac']:.2f}: exact={r['exact']} pred={r['pred']!r} ans={r['targets']} "
                    f"pre={r['prefill_sec']}s ({r['prefill_tok_s']} t/s) ttft={r['ttft_ms']}ms dec={r['decode_tok_s']}t/s "
                    f"vram={r['peak_vram_mib']:.0f}MiB hit={rs.get('mean_layer_head_hit_frac',0):.2f} "
                    f"(top16L={rs.get('layers_with_any_top16_hit',0)}/{rs.get('total_folded_layers',0)}, "
                    f"top48L={rs.get('layers_with_any_top48_hit',0)}/{rs.get('total_folded_layers',0)})",
                    flush=True,
                )
            mp2 = sum(x["prefill_sec"] for x in rows_262) / len(rows_262)
            report["phase_262k"][wname] = {
                "config": wcfg.to_dict(),
                "exact_count": sum(1 for x in rows_262 if x["exact"]),
                "n_trials": len(rows_262),
                "mean_recall": round(sum(x["recall"] for x in rows_262) / len(rows_262), 4),
                "mean_prefill_sec": round(mp2, 3),
                "mean_prefill_tok_s": round(262144.0 / max(mp2, 1e-6), 2),
                "mean_ttft_ms": round(sum(x["ttft_ms"] for x in rows_262) / len(rows_262), 2),
                "mean_decode_tok_s": round(sum(x["decode_tok_s"] for x in rows_262) / len(rows_262), 2),
                "max_vram_mib": round(max(x["peak_vram_mib"] for x in rows_262), 2),
                "rows": rows_262,
            }
            out_path.write_text(json.dumps(report, indent=2))

    report["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Path B v0.8 report to {out_path} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
