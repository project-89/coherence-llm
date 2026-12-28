"""Unified command-line interface for coherence-llm.

Commands:
  coherence-llm info <model>       Inspect RoPE UV/IR geometry & project KV virtual memory ratios (config-only)
  coherence-llm scan <model>       Run a deterministic Lohe Dynamical Anatomy scan
  coherence-llm imatrix <model>    Generate a Lohe-kick llama.cpp binary importance matrix
  coherence-llm pack <model>       Stream-pack a HF model into bit-packed CLR TQ4 weights (zero FP16 peak)
  coherence-llm serve <model>      Serve a packed or HF model over OpenAI-compatible HTTP + FoldKVCache
  coherence-llm verify             Run quick in-process math, healing & parity self-checks (CPU, zero downloads)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import torch


def _cmd_info(args: argparse.Namespace) -> int:
    from transformers import AutoConfig
    from coherence_llm.model_adapter import inspect_config

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    spec = inspect_config(cfg, block_size=args.block_size)
    projections = {
        f"{ctx // 1024}K": spec.project_virtual_memory_stats(
            ctx,
            sink_tokens=args.sink_tokens,
            window_size=args.window_size,
            k_unfold=args.k_unfold,
            cold_bits=args.cold_bits,
        )
        for ctx in (16384, 65536, 1048576)
    }
    out = {"spec": spec.to_dict(), "projections": projections}
    print(json.dumps(out, indent=2))
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from coherence_llm.anatomy import scan

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, trust_remote_code=args.trust_remote_code
    )
    if args.device != "auto":
        dev = torch.device(args.device)
    else:
        dev = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    model.to(dev).eval()

    if args.text_file:
        texts = [ln.strip() for ln in Path(args.text_file).read_text().splitlines() if ln.strip()]
    else:
        texts = [
            "In differential geometry, parallel transport along a connection relates tangent fibers across a curved manifold.",
            "Rotary position embeddings act as block-diagonal U(1) rotations whose relative phase depends only on token distance.",
            "Reversible virtual memory pairs a small exact local window with a quantized cold shadow and an infrared centroid radar.",
            "Orthogonal Procrustes alignment maps representations between independently trained models whenever their Gram matrices agree.",
        ]

    report = scan(
        model,
        texts,
        tokenizer=tokenizer,
        block_size=args.block_size,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=dev,
    )
    if args.output:
        report.to_json(args.output)
    print(json.dumps(report.summary(), indent=2))
    return 0


def _cmd_imatrix(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from coherence_llm.anatomy import scan
    from coherence_llm.optimize import generate_lohe_imatrix, write_imatrix

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, trust_remote_code=args.trust_remote_code
    )
    if args.device != "auto":
        dev = torch.device(args.device)
    else:
        dev = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    model.to(dev).eval()

    if args.text_file:
        texts = [ln.strip() for ln in Path(args.text_file).read_text().splitlines() if ln.strip()]
    else:
        texts = [
            "In differential geometry, parallel transport along a connection relates tangent fibers across a curved manifold.",
            "Rotary position embeddings act as block-diagonal U(1) rotations whose relative phase depends only on token distance.",
            "Reversible virtual memory pairs a small exact local window with a quantized cold shadow and an infrared centroid radar.",
            "Orthogonal Procrustes alignment maps representations between independently trained models whenever their Gram matrices agree.",
        ]

    report = scan(
        model,
        texts,
        tokenizer=tokenizer,
        block_size=args.block_size,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=dev,
    )
    d_ff = getattr(model.config, "intermediate_size", None)
    imatrix = generate_lohe_imatrix(
        report,
        boost_high_kick=args.boost,
        suppress_low_kick=args.suppress,
        intermediate_size=d_ff,
    )
    out_path = write_imatrix(imatrix, args.output)
    print(json.dumps({"status": "OK", "output": str(out_path), "num_tensors": len(imatrix)}, indent=2))
    return 0


def _cmd_verify(_args: argparse.Namespace) -> int:
    import tempfile
    import numpy as np
    import torch.nn as nn
    from coherence_llm.heal import solve_ridge_projection_update
    from coherence_llm.memory import (
        FoldKVCache,
        FoldKVConfig,
        LivingCache,
        MLAFoldConfig,
        MLAFoldLayer,
        MonoidFoldConfig,
        MonoidFoldLayer,
        apply_rope,
        invert_rope,
        pack_kivi_groupwise,
        quantize_4bit_clean,
        rope_cos_sin,
        unpack_kivi_groupwise,
    )
    from coherence_llm.portable import CrossModelAligner

    # 1. Exact RoPE invertibility
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    pos = torch.arange(0, 64, dtype=torch.float32)
    cos, sin = rope_cos_sin(inv_freq, pos, head_dim=32)
    x = torch.randn(1, 4, 64, 32)
    err_rope = float((invert_rope(apply_rope(x, cos.view(1, 1, 64, 32), sin.view(1, 1, 64, 32)), cos.view(1, 1, 64, 32), sin.view(1, 1, 64, 32)) - x).abs().max().item())
    assert err_rope < 1e-5, f"RoPE invertibility failed: {err_rope}"

    # 2. Clean post-quant IR mask invariant (max|UV| == 0.0)
    mask = torch.zeros(32, dtype=torch.bool)
    mask[8:16] = True
    mask[24:32] = True
    q = quantize_4bit_clean(torch.randn(2, 4, 32), mask=mask)
    uv_leak = float(q[..., ~mask].abs().max().item())
    assert uv_leak == 0.0, f"UV leak after clean 4-bit quant: {uv_leak}"

    # 3. 3-bit KIVI pack/unpack round-trip
    k = torch.randn(1, 4, 64, 32)
    v = torch.randn(1, 4, 64, 32)
    qb = pack_kivi_groupwise(k, v, n_bits=3, group_size=64, offload_to_cpu=True)
    kr, vr = unpack_kivi_groupwise(qb, dtype=torch.float32)
    assert kr.shape == k.shape and vr.shape == v.shape

    # 4. CrossModelAligner SO(D) Procrustes exactness on isometric synthetic pair
    rng = np.random.default_rng(42)
    X_a = rng.standard_normal((160, 64))
    Q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    if np.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    X_b = X_a @ Q
    aligner = CrossModelAligner.fit(X_a[:100], X_b[:100], dim=32)
    ev = aligner.evaluate(X_a[100:], X_b[100:])
    assert ev["top1"] == 1.0, f"Procrustes isometric top1 expected 1.0, got {ev['top1']}"

    # 5. Zero-backprop analytical Tuning Fork zero-drift + strict descent on pruned linear
    torch.manual_seed(0)
    lin = nn.Linear(16, 8, bias=False)
    X_cal = torch.randn(64, 16)
    Y_prist = lin(X_cal).detach()
    w_before_zd = lin.weight.detach().clone()
    e_b0, e_a0 = solve_ridge_projection_update(lin, X_cal, Y_prist, ridge_alpha=0.05)
    assert float((lin.weight - w_before_zd).abs().max().item()) == 0.0
    assert e_b0 < 1e-5 and e_a0 < 1e-5
    with torch.no_grad():
        lin.weight[:, :4].zero_()
    e_b1, e_a1 = solve_ridge_projection_update(lin, X_cal, Y_prist, ridge_alpha=0.05)
    assert e_a1 < e_b1 and float(lin.weight[:, :4].abs().max().item()) == 0.0

    # 6. MLA absorbed-latent layer & LivingCache SHA-256 persistence round-trip
    mla = MLAFoldLayer(
        layer_idx=0,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        inv_freq=1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8.0)),
        config=MLAFoldConfig(block_size=4, sink_tokens=2, window_size=4, k_unfold=2, cold_bits=3),
    )
    mla.append_latents(torch.randn(1, 14, 16), torch.randn(1, 14, 8), torch.randn(1, 14, 8))
    assert mla.num_archived_blocks == 2
    mla_out = mla.absorbed_attention(
        torch.randn(1, 2, 1, 8),
        torch.randn(1, 2, 1, 8),
        torch.randn(2, 8, 16),
        torch.randn(2, 8, 16),
        scaling=1.0 / (16.0**0.5),
    )
    assert mla_out.shape == (1, 2, 1, 8)

    cache = FoldKVCache(
        num_layers=1,
        head_dim=32,
        config=FoldKVConfig(block_size=4, sink_tokens=2, window_size=4, k_unfold=2, cold_bits=3),
        inv_freq=inv_freq,
    )
    cache.update(torch.randn(1, 2, 14, 32), torch.randn(1, 2, 14, 32), 0)
    with tempfile.TemporaryDirectory() as td:
        saved, digest = LivingCache.save(cache, Path(td) / "state.lcache")
        reloaded = LivingCache.load(saved)
        assert reloaded.get_seq_length() == cache.get_seq_length()

    # 7. Real-time binary-counter MonoidFoldLayer O(log T) popcount bound & exact mass conservation
    mf = MonoidFoldLayer(
        layer_idx=0,
        head_dim=32,
        config=MonoidFoldConfig(sink_tokens=4, exact_window=16, rung="c3l-gated", retain_evicted=True),
        inv_freq=inv_freq,
    )
    mf.append_tokens(torch.randn(1, 2, 120, 32), torch.randn(1, 2, 120, 32))
    assert mf.evicted_tokens == 100
    assert mf.n_live_bins == (100).bit_count()
    assert mf.conserved_mass == 120

    print(
        json.dumps(
            {
                "status": "PASS",
                "rope_invert_max_err": err_rope,
                "clean_4bit_uv_leak": uv_leak,
                "kivi3_packed_bytes": qb.theoretical_packed_bytes,
                "procrustes_isometric_top1": ev["top1"],
                "tuning_fork_pruned_rel_err": [round(e_b1, 4), round(e_a1, 4)],
                "mla_archived_blocks": mla.num_archived_blocks,
                "living_cache_sha256_prefix": digest[:16],
                "monoid_120tok_live_entries": mf.n_live_entries,
            },
            indent=2,
        )
    )
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    from coherence_llm.runtime import pack_hf_checkpoint_streaming

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    out_dir, sha, manifest = pack_hf_checkpoint_streaming(
        args.model,
        args.output,
        preset=args.preset,
        block_size=args.block_size,
        seed=args.seed,
        pack_device=args.device,
        dtype=dtype_map[args.dtype],
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "output": str(out_dir),
                "sha256": sha[:16],
                "quant_report": manifest["quant_report"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from coherence_llm.memory import FoldKVConfig
    from coherence_llm.runtime import CoherenceRuntimeEngine, build_http_server, load_packed_model

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dt = dtype_map[args.dtype]
    p = Path(args.model)
    if (p / "clr_pack_manifest.json").exists():
        model, tok, _ = load_packed_model(p, device=args.device, dtype=dt, verify=True)
    else:
        dev = (
            torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
            if args.device == "auto"
            else torch.device(args.device)
        )
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt, low_cpu_mem_usage=True).to(dev).eval()
    assert tok is not None, "Tokenizer not found in model directory."

    fcfg = FoldKVConfig(
        block_size=32,
        sink_tokens=4,
        window_size=args.window_size,
        k_unfold=args.k_unfold,
        prefill_k_unfold=0,
        keep_inactive_radars=False,
        cold_bits=3,
        cold_codec="kivi",
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        seam_halo=8,
        dense_first_layers=args.dense_first_layers,
        adaptive_k_max=48,
        adaptive_k_temp=0.5,
        adaptive_k_calibrate="std",
        adaptive_k_prefill=False,
        rebase_positions=True,
        rebase_sync_heads=True,
        rebase_sync_mode="zscore",
        decode_lock_chart=True,
        decode_lock_steps=16,
        offload_cold_to_cpu=bool(args.offload_cold),
    )
    engine = CoherenceRuntimeEngine(
        model,
        tok,
        model_name=str(args.model),
        fold_config=fcfg,
        session_dir=args.session_dir,
        use_fold_kv=not args.no_fold_kv,
    )
    srv = build_http_server(engine, host=args.host, port=args.port)
    print(
        json.dumps(
            {
                "status": "SERVING",
                "url": f"http://{args.host}:{args.port}",
                "model": args.model,
                "resident_weights": engine.resident_stats,
                "fold_kv": not args.no_fold_kv,
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coherence-llm",
        description="Plug-and-play Lohe Anatomy, Reversible Virtual-Memory KV, and Portable Memory for LLMs.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect model RoPE UV/IR geometry & memory projections (config-only).")
    p_info.add_argument("model", help="HuggingFace model ID or local path")
    p_info.add_argument("--block-size", type=int, default=32)
    p_info.add_argument("--sink-tokens", type=int, default=4)
    p_info.add_argument("--window-size", type=int, default=256)
    p_info.add_argument("--k-unfold", type=int, default=8)
    p_info.add_argument("--cold-bits", type=int, default=3)
    p_info.add_argument("--trust-remote-code", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_scan = sub.add_parser("scan", help="Run a Lohe Dynamical Anatomy scan on a HuggingFace CausalLM.")
    p_scan.add_argument("model", help="HuggingFace model ID or local path")
    p_scan.add_argument("--text-file", default=None, help="Optional newline-separated calibration text file")
    p_scan.add_argument("--output", "-o", default=None, help="Path to write full JSON anatomy report")
    p_scan.add_argument("--block-size", type=int, default=32)
    p_scan.add_argument("--max-length", type=int, default=128)
    p_scan.add_argument("--batch-size", type=int, default=4)
    p_scan.add_argument("--device", default="auto")
    p_scan.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p_scan.add_argument("--trust-remote-code", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_im = sub.add_parser("imatrix", help="Generate a Lohe-kick llama.cpp binary importance matrix.")
    p_im.add_argument("model", help="HuggingFace model ID or local path")
    p_im.add_argument("--output", "-o", required=True, help="Output path for binary imatrix file")
    p_im.add_argument("--text-file", default=None, help="Optional newline-separated calibration text file")
    p_im.add_argument("--boost", type=float, default=2.0)
    p_im.add_argument("--suppress", type=float, default=0.25)
    p_im.add_argument("--block-size", type=int, default=32)
    p_im.add_argument("--max-length", type=int, default=128)
    p_im.add_argument("--batch-size", type=int, default=4)
    p_im.add_argument("--device", default="auto")
    p_im.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p_im.add_argument("--trust-remote-code", action="store_true")
    p_im.set_defaults(func=_cmd_imatrix)

    p_pk = sub.add_parser("pack", help="Stream-pack a HuggingFace model into true bit-packed CLR TQ4 weights.")
    p_pk.add_argument("model", help="HuggingFace model ID or local safetensors directory")
    p_pk.add_argument("--output", "-o", required=True, help="Output directory for packed checkpoint")
    p_pk.add_argument("--preset", default="role", choices=["role", "matched", "stock_w4"])
    p_pk.add_argument("--block-size", type=int, default=64)
    p_pk.add_argument("--seed", type=int, default=42)
    p_pk.add_argument("--device", default="auto")
    p_pk.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p_pk.set_defaults(func=_cmd_pack)

    p_sv = sub.add_parser("serve", help="Serve a packed or HF model over OpenAI-compatible HTTP + FoldKVCache.")
    p_sv.add_argument("model", help="Packed checkpoint directory or HuggingFace model ID")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8000)
    p_sv.add_argument("--device", default="auto")
    p_sv.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p_sv.add_argument("--window-size", type=int, default=256)
    p_sv.add_argument("--k-unfold", type=int, default=16)
    p_sv.add_argument("--dense-first-layers", type=int, default=2)
    p_sv.add_argument("--offload-cold", action="store_true")
    p_sv.add_argument("--no-fold-kv", action="store_true")
    p_sv.add_argument("--session-dir", default=None, help="Directory for SHA-256 LivingCache session persistence")
    p_sv.set_defaults(func=_cmd_serve)

    p_ver = sub.add_parser("verify", help="Run built-in CPU math, healing & invariant self-checks (no downloads).")
    p_ver.set_defaults(func=_cmd_verify)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
