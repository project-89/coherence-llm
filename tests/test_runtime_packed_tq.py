"""Unit & integration tests for the v1.0 real bit-packed runtime (``coherence_llm.runtime``)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from coherence_llm import FoldKVConfig, LivingCache, anatomy, attach_fold_memory, heal, optimize
from coherence_llm.memory.quant import bitpack_last_dim, bitunpack_last_dim, packed_dim_size
from coherence_llm.optimize.tq_quant import (
    quantize_model_clr_tq,
    quantize_model_stock_uniform_w4,
    quantize_tensor_group_uniform,
    quantize_tensor_rht_lloyd_max,
)
from coherence_llm.runtime import (
    CoherenceRuntimeEngine,
    PackedSplitUVLinear,
    PackedTQLinear,
    build_http_server,
    load_packed_model,
    measure_model_resident_bytes,
    pack_hf_checkpoint_streaming,
    pack_model_clr_tq,
    pack_model_stock_uniform_w4,
    pack_o_proj_in_place,
    save_packed_model,
)


def test_bitpack_6bit_exact_roundtrip_aligned_and_unaligned() -> None:
    torch.manual_seed(101)
    for d in (4, 16, 64, 96, 100, 128, 131):
        codes = torch.randint(0, 64, (7, d), dtype=torch.uint8)
        pk = bitpack_last_dim(codes, 6)
        assert pk.shape[-1] == packed_dim_size(d, 6)
        rec = bitunpack_last_dim(pk, 6, d)
        assert torch.equal(codes, rec)


def test_packed_tq_linear_exact_mathematical_parity_all_modes_and_unaligned() -> None:
    torch.manual_seed(102)
    cases = [
        (128, 64, 4, 64, "rht_lm"),
        (128, 64, 3, 64, "rht_lm"),
        (128, 64, 2, 64, "rht_lm"),
        (128, 64, 6, 64, "rht_uniform"),
        (128, 64, 4, 128, "uniform"),
        (128, 64, 6, 64, "uniform"),
        (128, 64, 8, 128, "uniform"),
        # Unaligned input dims (96 not divisible by 64, 100 not divisible by 64)
        (96, 128, 4, 64, "rht_lm"),
        (100, 72, 6, 64, "rht_uniform"),
        (96, 64, 3, 64, "rht_lm"),
    ]
    for in_f, out_f, nb, blk, mode in cases:
        lin = nn.Linear(in_f, out_f, bias=True).eval()
        x = torch.randn(3, 5, in_f)
        if mode.startswith("rht"):
            wq, pb_ref = quantize_tensor_rht_lloyd_max(lin.weight.data, n_bits=nb, block_size=blk, seed=42, dual_scale=False)
        else:
            wq, pb_ref = quantize_tensor_group_uniform(lin.weight.data, n_bits=nb, group_size=blk)
        y_ref = F.linear(x, wq, lin.bias.data)

        packed = PackedTQLinear.from_linear(lin, n_bits=nb, block_size=blk, mode=mode, seed=42)
        y_pk = packed(x)
        max_diff = float((y_pk - y_ref).abs().max().item())
        assert max_diff < 5e-5, f"Parity failed for {(in_f, out_f, nb, blk, mode)}: {max_diff}"

        # Resident bytes MUST match theoretical formula unconditionally across aligned and unaligned shapes
        assert packed.resident_weight_bytes == pb_ref, (
            f"Bytes mismatch {(in_f, out_f, nb, blk, mode)}: {packed.resident_weight_bytes} != {pb_ref}"
        )
        # Dequantized full weight matches fake-quant weight
        w_rec = packed.dequantize_full_weight(dtype=torch.float32)
        assert float((w_rec - wq).abs().max().item()) < 5e-5


def test_packed_model_parity_resident_memory_and_fail_closed_save_load() -> None:
    torch.manual_seed(103)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    m_base = Qwen3ForCausalLM(cfg).eval()
    x_ids = torch.randint(1, 128, (2, 24))
    base_bytes = measure_model_resident_bytes(m_base)["total_resident_bytes"]

    # 1. Exact parity: pack_model_stock_uniform_w4 vs fake-quant quantize_model_stock_uniform_w4
    m_fake_s = Qwen3ForCausalLM(cfg).eval()
    m_fake_s.load_state_dict(m_base.state_dict())
    rep_fake_s = quantize_model_stock_uniform_w4(m_fake_s, n_bits=4, group_size=64)

    m_pack_s = Qwen3ForCausalLM(cfg).eval()
    m_pack_s.load_state_dict(m_base.state_dict())
    rep_pack_s = pack_model_stock_uniform_w4(m_pack_s, n_bits=4, group_size=64)
    assert rep_fake_s.packed_linear_bytes == rep_pack_s.packed_linear_bytes
    with torch.inference_mode():
        ls_fake = m_fake_s(input_ids=x_ids, use_cache=False).logits
        ls_pack = m_pack_s(input_ids=x_ids, use_cache=False).logits
    assert float((ls_fake - ls_pack).abs().max().item()) < 1e-4

    # 2. Exact parity: pack_model_clr_tq vs fake-quant quantize_model_clr_tq + real resident byte shrink!
    cal = torch.randint(1, 128, (4, 32))
    anat = anatomy.scan(m_base, cal, block_size=8, batch_size=2)

    m_fake_c = Qwen3ForCausalLM(cfg).eval()
    m_fake_c.load_state_dict(m_base.state_dict())
    rep_fake_c = quantize_model_clr_tq(
        m_fake_c, anat, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6,
        bits_boundary=8, bits_low_kick=3, low_kick_frac=0.5, boundary_first=1, boundary_last=1, block_size=64, seed=42,
    )

    m_pack_c = Qwen3ForCausalLM(cfg).eval()
    m_pack_c.load_state_dict(m_base.state_dict())
    rep_pack_c = pack_model_clr_tq(
        m_pack_c, anat, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6,
        bits_boundary=8, bits_low_kick=3, low_kick_frac=0.5, boundary_first=1, boundary_last=1, block_size=64, seed=42,
    )
    assert rep_fake_c.packed_linear_bytes == rep_pack_c.packed_linear_bytes
    res_c = measure_model_resident_bytes(m_pack_c)
    assert res_c["packed_linear_bytes"] == rep_pack_c.packed_linear_bytes
    assert res_c["total_resident_bytes"] < base_bytes * 0.45  # Huge real memory drop vs FP32!
    with torch.inference_mode():
        lc_fake = m_fake_c(input_ids=x_ids, use_cache=False).logits
        lc_pack = m_pack_c(input_ids=x_ids, use_cache=False).logits
    assert float((lc_fake - lc_pack).abs().max().item()) < 1e-4

    # 3. Full unified stack: GQA compaction + SplitUV + skip_o_proj pack -> Tuning Fork -> pack_o_proj_in_place
    m_uni = Qwen3ForCausalLM(cfg).eval()
    m_uni.load_state_dict(m_base.state_dict())
    prist = heal.capture_pristine_targets(m_uni, cal, targets=("o_proj",), batch_size=2)
    optimize.fold_kv_groups_mean_bias(m_uni, anat, groups_per_layer=1, layers=[2, 3], compact=True)
    optimize.apply_split_uv_factoring(m_uni, cut_ratio=0.25, block_size=8)
    rep_pre = pack_model_clr_tq(
        m_uni, anat, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6,
        bits_boundary=8, bits_low_kick=3, low_kick_frac=0.5, boundary_first=1, boundary_last=1,
        block_size=64, seed=42, skip_o_proj=True,
    )
    tf = heal.heal_closed_form_tuning_fork(m_uni, cal, prist, batch_size=2)
    assert tf.mean_o_proj_err_after <= tf.mean_o_proj_err_before
    rep_full = pack_o_proj_in_place(
        m_uni, rep_pre, bits_attn_o=6, bits_boundary=8, boundary_first=1, boundary_last=1, block_size=64, seed=42
    )
    # Zero remaining raw nn.Linear inside transformer layers!
    for lyr in m_uni.model.layers:
        for mod in lyr.modules():
            assert not isinstance(mod, nn.Linear), "Found unpacked nn.Linear inside packed transformer layer!"
    assert any(isinstance(m, PackedSplitUVLinear) for m in m_uni.modules())
    assert measure_model_resident_bytes(m_uni)["packed_linear_bytes"] == rep_full.packed_linear_bytes

    # 4. Save -> Load zero-FP16-peak round-trip (0.0 logit drift) + fail-closed SHA-256 tamper rejection!
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td) / "packed_uni"
        save_packed_model(m_uni, pdir, quant_report=rep_full)
        m_rel, _, man = load_packed_model(pdir, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
        assert man["quant_report"]["packed_linear_bytes"] == rep_full.packed_linear_bytes
        with torch.inference_mode():
            out_orig = m_uni(input_ids=x_ids, use_cache=False).logits
            out_rel = m_rel(input_ids=x_ids, use_cache=False).logits
        assert float((out_orig - out_rel).abs().max().item()) == 0.0
        # Verify tied lm_head shares exact storage
        assert m_rel.lm_head.weight.data_ptr() == m_rel.model.embed_tokens.weight.data_ptr()

        # FoldKVCache + LivingCache 0.0-drift composition on reloaded packed unified model!
        fcfg = FoldKVConfig(
            block_size=8, sink_tokens=4, window_size=16, k_unfold=3, prefill_k_unfold=0,
            cold_bits=3, cold_codec="kivi", radar_subblocks=4, rebase_positions=True,
            rebase_sync_heads=True, rebase_sync_mode="zscore", offload_cold_to_cpu=False,
        )
        hist = torch.randint(1, 128, (1, 96))
        q = torch.randint(1, 128, (1, 4))
        with attach_fold_memory(m_rel, fcfg) as fc:
            with torch.inference_mode():
                with fc.bulk_prefill():
                    m_rel(input_ids=hist, past_key_values=fc, use_cache=True)
                lpath, _ = LivingCache.save(fc, Path(td) / "s.lcache")
                fc2 = LivingCache.load(lpath, device="cpu", verify=True)
                oq1 = m_rel(input_ids=q, past_key_values=fc, use_cache=True).logits
        with attach_fold_memory(m_rel, fc2):
            with torch.inference_mode():
                oq2 = m_rel(input_ids=q, past_key_values=fc2, use_cache=True).logits
        assert float((oq1 - oq2).abs().max().item()) == 0.0

        # Fail-closed tamper check
        wp = pdir / "packed_weights.safetensors"
        raw = bytearray(wp.read_bytes())
        raw[-1] ^= 0xFF
        wp.write_bytes(bytes(raw))
        try:
            load_packed_model(pdir, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
            assert False, "Expected ValueError on tampered packed_weights.safetensors"
        except ValueError as exc:
            assert "SHA-256" in str(exc)


def test_streaming_checkpoint_packer_and_http_server() -> None:
    torch.manual_seed(104)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    m_fp = Qwen3ForCausalLM(cfg).eval()
    x_ids = torch.randint(1, 128, (1, 16))

    with tempfile.TemporaryDirectory() as td:
        hf_dir = Path(td) / "hf_src"
        m_fp.save_pretrained(hf_dir, safe_serialization=True)

        # Stream-pack preset="role" directly from safetensors on disk
        pk_dir = Path(td) / "pk_stream"
        pack_hf_checkpoint_streaming(
            hf_dir, pk_dir, preset="role", boundary_first=1, boundary_last=1, block_size=64,
            seed=42, pack_device="cpu", dtype=torch.float32,
        )
        m_stream, _, _ = load_packed_model(pk_dir, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)

        # Must match in-memory pack_model_clr_tq identically (0.0 diff)!
        m_mem = Qwen3ForCausalLM(cfg).eval()
        m_mem.load_state_dict(m_fp.state_dict())
        pack_model_clr_tq(
            m_mem, None, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6,
            bits_boundary=8, bits_low_kick=None, boundary_first=1, boundary_last=1, block_size=64, seed=42,
        )
        with torch.inference_mode():
            y_stream = m_stream(input_ids=x_ids, use_cache=False).logits
            y_mem = m_mem(input_ids=x_ids, use_cache=False).logits
        assert float((y_stream - y_mem).abs().max().item()) == 0.0

        # Minimal dummy tokenizer to exercise OpenAI-compatible HTTP server + LivingCache session
        class _DummyTok:
            eos_token_id = 0

            def encode(self, text: str, return_tensors: str | None = None):
                ids = [((ord(c) % 120) + 1) for c in text[:48]] or [1]
                return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                return " ".join(str(i) for i in ids)

        engine = CoherenceRuntimeEngine(
            m_stream,
            _DummyTok(),
            model_name="tiny-packed-qwen3",
            fold_config=FoldKVConfig(
                block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
                cold_bits=3, cold_codec="kivi", radar_subblocks=2, dense_first_layers=1,
                rebase_positions=True, offload_cold_to_cpu=False,
            ),
            session_dir=Path(td) / "sessions",
            use_fold_kv=True,
        )
        srv = build_http_server(engine, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                health = json.loads(r.read().decode())
            assert health["status"] == "ok" and health["resident_weights"]["packed_tq_modules"] > 0

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Hello coherence lattice packed runtime test!"}],
                        "max_tokens": 4,
                        "session_id": "demo_sess",
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                resp = json.loads(r.read().decode())
            assert len(resp["choices"]) == 1 and resp["usage"]["completion_tokens"] == 4
            assert resp["coherence_telemetry"]["living_cache_sha256_prefix"] is not None
            assert (Path(td) / "sessions" / "demo_sess.lcache").exists()
        finally:
            srv.shutdown()
            srv.server_close()


def test_native_metal_and_cpu_fused_kernels_exact_parity() -> None:
    """Verify native compiled C++17 CPU and Apple Silicon Metal MSL fused kernels across W3/W4/W6/W8."""
    import os
    from coherence_llm.runtime import has_metal_tq, load_native_tq_cpu_lib

    torch.manual_seed(111)
    cases = [
        # (in_f, out_f, n_bits, block_size, mode, has_bias)
        (128, 67, 4, 64, "rht_lm", True),
        (256, 73, 4, 128, "rht_lm", False),
        (512, 65, 4, 256, "rht_lm", True),
        (128, 64, 4, 32, "rht_lm", False),
        (128, 69, 3, 64, "rht_lm", True),
        (256, 65, 3, 128, "rht_uniform", False),
        (128, 71, 6, 64, "rht_uniform", True),
        (256, 64, 6, 128, "uniform", False),
        (128, 64, 8, 64, "uniform", True),
        (256, 67, 8, 128, "uniform", False),
        # Unaligned in_features (RHT zero-pads on the fly inside fused kernel!)
        (96, 73, 4, 64, "rht_lm", True),
        (100, 69, 6, 64, "rht_uniform", True),
        (96, 65, 3, 64, "rht_lm", False),
    ]

    # 1. Native C++17 CPU vs PyTorch fallback (exact FP32 parity)
    if load_native_tq_cpu_lib() is not None:
        for in_f, out_f, nb, blk, mode, has_bias in cases:
            lin = nn.Linear(in_f, out_f, bias=has_bias).eval()
            pk = PackedTQLinear.from_linear(lin, n_bits=nb, block_size=blk, mode=mode, seed=42)
            for M in (1, 3, 9):
                x = torch.randn(M, in_f)
                y_nat = pk(x)
                assert pk._last_backend == "cpu_native_gemv"
                os.environ["COHERENCE_DISABLE_NATIVE_TQ_CPU"] = "1"
                try:
                    y_fb = pk(x)
                    assert pk._last_backend == "pytorch_fallback"
                finally:
                    os.environ.pop("COHERENCE_DISABLE_NATIVE_TQ_CPU", None)
                diff = float((y_nat - y_fb).abs().max().item())
                assert diff < 1e-4, f"CPU native mismatch {(in_f, out_f, nb, blk, mode, M)}: {diff}"

    # 2. Native Apple Silicon Metal MSL (M <= 4 fused GEMV + M > 4 fused RHT & tile unpack) across FP32/FP16/BF16!
    if has_metal_tq():
        dev = torch.device("mps")
        for dt, tol in ((torch.float32, 1e-4), (torch.float16, 1e-3), (torch.bfloat16, 2e-2)):
            for in_f, out_f, nb, blk, mode, has_bias in cases:
                lin = nn.Linear(in_f, out_f, bias=has_bias).to(device=dev, dtype=dt).eval()
                pk = PackedTQLinear.from_linear(lin, n_bits=nb, block_size=blk, mode=mode, seed=42)
                w_ref = pk.dequantize_full_weight(dtype=torch.float32)
                b_ref = pk.bias.float() if pk.bias is not None else None
                for M, exp_backend in ((1, "metal_gemv"), (3, "metal_gemv"), (12, "metal_tile")):
                    x = torch.randn(M, in_f, device=dev, dtype=dt)
                    with torch.inference_mode():
                        y_m = pk(x)
                        assert pk._last_backend == exp_backend
                        y_ref = F.linear(x.float(), w_ref, b_ref)
                    if dt == torch.float32:
                        err = float((y_m.float() - y_ref).abs().max().item())
                    else:
                        err = float((y_m.float() - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item())
                    assert err < tol, f"Metal mismatch {(dt, in_f, out_f, nb, blk, mode, M)}: {err}"

        # Also verify Qwen2 (q/k/v bias=True + untied lm_head) streaming pack + reload exact 0.0 drift!
        cfg2 = Qwen2Config(
            vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        m2 = Qwen2ForCausalLM(cfg2).eval()
        hf2 = Path(td) / "hf_qwen2"
        pk2 = Path(td) / "pk_qwen2"
        m2.save_pretrained(hf2, safe_serialization=True)
        pack_hf_checkpoint_streaming(
            hf2, pk2, preset="matched", block_size=64, seed=42, pack_device="cpu", dtype=torch.float32
        )
        m2_rel, _, _ = load_packed_model(pk2, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
        m2_mem = Qwen2ForCausalLM(cfg2).eval()
        m2_mem.load_state_dict(m2.state_dict())
        pack_model_clr_tq(
            m2_mem, None, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4,
            bits_boundary=4, bits_low_kick=None, boundary_first=0, boundary_last=0, block_size=128, seed=42,
        )
        with torch.inference_mode():
            d2 = float((m2_rel(input_ids=x_ids, use_cache=False).logits - m2_mem(input_ids=x_ids, use_cache=False).logits).abs().max().item())
        assert d2 == 0.0
        assert m2_rel.model.layers[0].self_attn.q_proj.bias is not None


def test_r1_regressions_memory_session_tied_factored_and_dtype() -> None:
    """Regression suite covering all 7 Astra R1 P1s + P2-1/P2-3."""
    import hashlib
    import urllib.error
    from safetensors.torch import save_file
    from coherence_llm.optimize.casimir_asvd import FactoredLinear
    from coherence_llm.runtime.packed_tq import _sha256_file

    torch.manual_seed(105)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    m_base = Qwen3ForCausalLM(cfg).eval()
    x_ids = torch.randint(1, 128, (1, 16))

    # P1-7: Exact byte + logit parity on BOTH aligned (rank=128) AND unaligned (rank=64, group_size=128) FactoredLinear!
    u_f, s_f, vh_f = torch.linalg.svd(m_base.model.layers[1].mlp.down_proj.weight.data.float(), full_matrices=False)
    for r_fac in (128, 64):
        m_fac_fake = Qwen3ForCausalLM(cfg).eval()
        m_fac_fake.load_state_dict(m_base.state_dict())
        m_fac_pack = Qwen3ForCausalLM(cfg).eval()
        m_fac_pack.load_state_dict(m_base.state_dict())
        down_f = (s_f[:r_fac].sqrt().unsqueeze(1) * vh_f[:r_fac, :]).contiguous()
        up_f = (u_f[:, :r_fac] * s_f[:r_fac].sqrt().unsqueeze(0)).contiguous()
        for m_cur in (m_fac_fake, m_fac_pack):
            m_cur.model.layers[1].mlp.down_proj = FactoredLinear(down_f, up_f)
        rep_ff = quantize_model_stock_uniform_w4(m_fac_fake, n_bits=4, group_size=128)
        rep_fp = pack_model_stock_uniform_w4(m_fac_pack, n_bits=4, group_size=128)
        assert rep_ff.packed_linear_bytes == rep_fp.packed_linear_bytes, f"rank={r_fac}: {rep_ff.packed_linear_bytes} != {rep_fp.packed_linear_bytes}"
        assert m_fac_pack.model.layers[1].mlp.down_proj.down.block_size == 128
        assert m_fac_pack.model.layers[1].mlp.down_proj.up.block_size == 128
        with torch.inference_mode():
            diff_fac = float((m_fac_fake(input_ids=x_ids, use_cache=False).logits - m_fac_pack(input_ids=x_ids, use_cache=False).logits).abs().max().item())
        assert diff_fac < 1e-4
    # P1-5 / v1.1: Backend tracking on CPU (native C++17 when compiler present, explicit fallback when disabled)
    import os
    from coherence_llm.runtime import load_native_tq_cpu_lib
    expected_cpu_backend = "cpu_native_gemv" if load_native_tq_cpu_lib() is not None else "pytorch_fallback"
    assert m_fac_pack.model.layers[0].self_attn.q_proj._last_backend == expected_cpu_backend
    old_dis = os.environ.get("COHERENCE_DISABLE_NATIVE_TQ_CPU")
    os.environ["COHERENCE_DISABLE_NATIVE_TQ_CPU"] = "1"
    try:
        with torch.inference_mode():
            _ = m_fac_pack(input_ids=x_ids, use_cache=False)
        assert m_fac_pack.model.layers[0].self_attn.q_proj._last_backend == "pytorch_fallback"
    finally:
        if old_dis is None:
            os.environ.pop("COHERENCE_DISABLE_NATIVE_TQ_CPU", None)
        else:
            os.environ["COHERENCE_DISABLE_NATIVE_TQ_CPU"] = old_dis

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # P1-1: chunked _sha256_file matches hashlib.sha256 & load_packed_model leaves zero meta tensors
        probe = tdp / "chunk.bin"
        probe.write_bytes(b"coherence-lattice" * 1000)
        assert _sha256_file(probe, chunk_bytes=128) == hashlib.sha256(probe.read_bytes()).hexdigest()

        # P2-1: FP32 safetensors stream-packed with dtype=float16 matches cast-first in-memory FP16 pack (0.0 diff)
        hf_f32 = tdp / "hf_f32"
        m_base.save_pretrained(hf_f32, safe_serialization=True)
        pk_f16 = tdp / "pk_f16"
        pack_hf_checkpoint_streaming(
            hf_f32, pk_f16, preset="matched", seed=42, pack_device="cpu", dtype=torch.float16
        )
        m_str_f16, _, _ = load_packed_model(pk_f16, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
        assert all(t.device.type != "meta" for t in list(m_str_f16.parameters()) + list(m_str_f16.buffers()))
        m_mem_f16 = Qwen3ForCausalLM(cfg).eval()
        m_mem_f16.load_state_dict({k: v.to(dtype=torch.float16) for k, v in m_base.state_dict().items()})
        pack_model_clr_tq(
            m_mem_f16, None, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4,
            bits_boundary=4, bits_low_kick=None, boundary_first=0, boundary_last=0, block_size=128, seed=42,
        )
        m_mem_f16 = m_mem_f16.float()
        # Note: scales stay fp16 inside PackedTQLinear while embeddings/norms cast cleanly to fp32
        for mod in m_mem_f16.modules():
            if isinstance(mod, PackedTQLinear):
                mod.scales = mod.scales.to(dtype=torch.float16)
        with torch.inference_mode():
            d_f16 = float((m_str_f16(input_ids=x_ids, use_cache=False).logits - m_mem_f16(input_ids=x_ids, use_cache=False).logits).abs().max().item())
        assert d_f16 == 0.0

        # P1-4: Tied-weight canonicalization for (a) BOTH embed_tokens & lm_head saved, and (b) head-only saved!
        base_sd = {k: v.detach().cpu().contiguous() for k, v in m_base.state_dict().items()}
        # (a) Both present and equal
        hf_both = tdp / "hf_both"
        hf_both.mkdir()
        cfg.save_pretrained(hf_both)
        sd_both = dict(base_sd)
        sd_both["lm_head.weight"] = base_sd["model.embed_tokens.weight"].clone()
        save_file(sd_both, str(hf_both / "model.safetensors"))
        pk_both = tdp / "pk_both"
        _, _, man_both = pack_hf_checkpoint_streaming(
            hf_both, pk_both, preset="matched", seed=42, pack_device="cpu", dtype=torch.float32
        )
        assert man_both["tied_weights"] == {"lm_head.weight": "model.embed_tokens.weight"}
        m_both, _, _ = load_packed_model(pk_both, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
        assert m_both.lm_head.weight.data_ptr() == m_both.model.embed_tokens.weight.data_ptr()

        # (b) Head-only present (no model.embed_tokens.weight key)
        hf_head = tdp / "hf_head"
        hf_head.mkdir()
        cfg.save_pretrained(hf_head)
        sd_head = {k: v for k, v in base_sd.items() if k != "model.embed_tokens.weight"}
        sd_head["lm_head.weight"] = base_sd["model.embed_tokens.weight"].clone()
        save_file(sd_head, str(hf_head / "model.safetensors"))
        pk_head = tdp / "pk_head"
        _, _, man_head = pack_hf_checkpoint_streaming(
            hf_head, pk_head, preset="matched", seed=42, pack_device="cpu", dtype=torch.float32
        )
        assert man_head["tied_weights"] == {"lm_head.weight": "model.embed_tokens.weight"}
        m_head, _, _ = load_packed_model(pk_head, device="cpu", dtype=torch.float32, verify=True, load_tokenizer=False)
        assert m_head.lm_head.weight.data_ptr() == m_head.model.embed_tokens.weight.data_ptr()
        with torch.inference_mode():
            d_tied = float((m_both(input_ids=x_ids, use_cache=False).logits - m_head(input_ids=x_ids, use_cache=False).logits).abs().max().item())
        assert d_tied == 0.0

        # P1-2, P1-3, P2-3: Multi-turn prefix-verified session resume, strict session_id, fingerprint binding & finish_reason
        class _BijectiveCharTok:
            eos_token_id = 0

            def encode(self, text: str, return_tensors: str | None = None):
                ids = [max(1, min(127, ord(c))) for c in text] or [1]
                return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                return "".join(chr(int(i)) for i in ids if not (skip_special_tokens and int(i) == 0))

        tok = _BijectiveCharTok()
        fcfg = FoldKVConfig(
            block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
            cold_bits=3, cold_codec="kivi", radar_subblocks=2, dense_first_layers=1,
            rebase_positions=True, offload_cold_to_cpu=False,
        )
        sess_dir = tdp / "sessions"
        engine = CoherenceRuntimeEngine(
            m_both, tok, model_name="tiny-qwen3-a", fold_config=fcfg, session_dir=sess_dir, use_fold_kv=True
        )
        # Turn 1 (hits max_tokens -> finish_reason == "length", P2-3)
        r1 = engine.generate_chat(
            [{"role": "user", "content": "Hi"}], max_tokens=4, temperature=0.0, session_id="chat_01"
        )
        assert r1["choices"][0]["finish_reason"] == "length"
        seq1 = r1["coherence_telemetry"]["fold_kv"]["seq_len"]
        assert seq1 == r1["usage"]["total_tokens"]

        # Turn 2 extends Turn 1: MUST append ONLY new suffix (no repeated history!)
        msgs2 = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "Next"},
        ]
        r2 = engine.generate_chat(msgs2, max_tokens=4, temperature=0.0, session_id="chat_01")
        assert r2["coherence_telemetry"]["fold_kv"]["seq_len"] == r2["usage"]["total_tokens"]
        assert r2["coherence_telemetry"]["fold_kv"]["seq_len"] < seq1 + r2["usage"]["total_tokens"]

        # Diverging prompt on same session_id MUST fail closed (P1-2)
        try:
            engine.generate_chat([{"role": "user", "content": "Completely different"}], max_tokens=2, session_id="chat_01")
            assert False, "Expected ValueError for diverging prompt on existing session_id"
        except ValueError as exc:
            assert "prefix" in str(exc).lower()

        # Different weights under IDENTICAL model_name, arch, tokenizer & resident_bytes MUST fail closed (P1-3)!
        torch.manual_seed(999)
        m_other_weights = Qwen3ForCausalLM(cfg).eval()
        pack_model_clr_tq(
            m_other_weights, None, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4,
            bits_boundary=4, bits_low_kick=None, boundary_first=0, boundary_last=0, block_size=128, seed=42,
        )
        engine_same_name_diff_w = CoherenceRuntimeEngine(
            m_other_weights, tok, model_name="tiny-qwen3-a", fold_config=fcfg, session_dir=sess_dir, use_fold_kv=True
        )
        assert engine_same_name_diff_w.model_fingerprint != engine.model_fingerprint
        try:
            engine_same_name_diff_w.generate_chat(msgs2 + [{"role": "user", "content": "More"}], max_tokens=2, session_id="chat_01")
            assert False, "Expected ValueError when different weights reuse same model_name session"
        except ValueError as exc:
            assert "fingerprint" in str(exc).lower()

        # P1-2: Post-eviction session equivalence (Astra R2 untied Qwen3 seed-107 cold-eviction repro!)
        torch.manual_seed(107)
        cfg_u = Qwen3Config(
            vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=256,
            tie_word_embeddings=False,
        )
        m_u = Qwen3ForCausalLM(cfg_u).eval()
        pack_model_clr_tq(
            m_u, None, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4,
            bits_boundary=4, bits_low_kick=None, boundary_first=0, boundary_last=0, block_size=128, seed=42,
        )
        long_u1 = "A" * 52  # forces multiple cold-block evictions past window=16, block_size=8!
        # (a) With prefill_k_unfold == k_unfold == 2: resumed session matches FRESH replay to < 1e-5 & identical tokens!
        fcfg_eq = FoldKVConfig(
            block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=2,
            cold_bits=3, cold_codec="kivi", radar_subblocks=2, dense_first_layers=1,
            rebase_positions=True, offload_cold_to_cpu=False,
        )
        eng_eq = CoherenceRuntimeEngine(
            m_u, tok, model_name="untied-eq", fold_config=fcfg_eq, session_dir=tdp / "sess_eq", use_fold_kv=True
        )
        eq_r1 = eng_eq.generate_chat([{"role": "user", "content": long_u1}], max_tokens=8, temperature=0.0, session_id="evict_eq")
        assert eq_r1["coherence_telemetry"]["session_equivalence"] == "live_exact_and_fresh_exact"
        assert eq_r1["coherence_telemetry"]["fold_kv"]["cold_packed_mib"] > 0
        eq_msgs2 = [
            {"role": "user", "content": long_u1},
            {"role": "assistant", "content": eq_r1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "Followup question"},
        ]
        eq_r2_resumed = eng_eq.generate_chat(eq_msgs2, max_tokens=8, temperature=0.0, session_id="evict_eq")
        eq_r2_fresh = eng_eq.generate_chat(eq_msgs2, max_tokens=8, temperature=0.0, session_id=None)
        assert eq_r2_resumed["choices"][0]["message"]["content"] == eq_r2_fresh["choices"][0]["message"]["content"]

        # (b) With fast prefill_k_unfold=0 != k_unfold=2: telemetry explicitly narrows contract & live-vs-reloaded is 0.0 drift!
        fcfg_fast = FoldKVConfig(
            block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
            cold_bits=3, cold_codec="kivi", radar_subblocks=2, dense_first_layers=1,
            rebase_positions=True, offload_cold_to_cpu=False,
        )
        eng_fast = CoherenceRuntimeEngine(
            m_u, tok, model_name="untied-fast", fold_config=fcfg_fast, session_dir=tdp / "sess_fast", use_fold_kv=True
        )
        fr1 = eng_fast.generate_chat([{"role": "user", "content": long_u1}], max_tokens=8, temperature=0.0, session_id="evict_fast")
        assert fr1["coherence_telemetry"]["session_equivalence"] == "live_exact_only_prefill_k_unfold_differs"
        assert fr1["coherence_telemetry"]["fold_kv"]["cold_packed_mib"] > 0
        # Verify 0.0 drift between saved/reloaded Turn 2 vs continuous live in-memory Turn 2 after cold eviction
        f_msgs2 = [
            {"role": "user", "content": long_u1},
            {"role": "assistant", "content": fr1["choices"][0]["message"]["content"]},
            {"role": "user", "content": "Followup question"},
        ]
        fr2_reloaded = eng_fast.generate_chat(f_msgs2, max_tokens=8, temperature=0.0, session_id="evict_fast")
        p1_ids = tok.encode(eng_fast._format_messages([{"role": "user", "content": long_u1}]), return_tensors="pt")
        p2_ids = tok.encode(eng_fast._format_messages(f_msgs2), return_tensors="pt")
        with attach_fold_memory(m_u, fcfg_fast) as fc_live:
            with torch.inference_mode():
                with fc_live.bulk_prefill():
                    o_l = m_u(input_ids=p1_ids, past_key_values=fc_live, use_cache=True)
                l_lg = o_l.logits[:, -1, :]
                live_g1: list[int] = []
                for _ in range(8):
                    nx = l_lg.argmax(dim=-1, keepdim=True)
                    live_g1.append(int(nx.item()))
                    l_lg = m_u(input_ids=nx, past_key_values=fc_live, use_cache=True).logits[:, -1, :]
                assert tok.decode(live_g1) == fr1["choices"][0]["message"]["content"]
                with fc_live.bulk_prefill():
                    o_l2 = m_u(input_ids=p2_ids[:, p1_ids.shape[1] + 8 :], past_key_values=fc_live, use_cache=True)
                l_lg2 = o_l2.logits[:, -1, :]
                live_g2: list[int] = []
                for _ in range(8):
                    nx = l_lg2.argmax(dim=-1, keepdim=True)
                    live_g2.append(int(nx.item()))
                    l_lg2 = m_u(input_ids=nx, past_key_values=fc_live, use_cache=True).logits[:, -1, :]
        assert tok.decode(live_g2) == fr2_reloaded["choices"][0]["message"]["content"]

        # Invalid session_id forms ("ab.c", "", 123, False, 65-char) MUST ALL fail closed with HTTP 400 (P1-3)
        srv = build_http_server(engine, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for bad_sid in ("ab.c", "../bad", "", 123, False, "a" * 65):
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({"messages": [{"role": "user", "content": "Hi"}], "session_id": bad_sid}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    urllib.request.urlopen(bad_req, timeout=5)
                    assert False, f"Expected HTTP 400 on invalid session_id={bad_sid!r}"
                except urllib.error.HTTPError as err:
                    assert err.code == 400, f"Expected 400 for {bad_sid!r}, got {err.code}"
        finally:
            srv.shutdown()
            srv.server_close()


def test_native_metal_and_cpu_fused_kernels_exact_parity() -> None:
    """Verify native compiled C++17 CPU and Apple Silicon Metal MSL fused kernels across W3/W4/W6/W8."""
    import os
    from coherence_llm.runtime import has_metal_tq, load_native_tq_cpu_lib

    torch.manual_seed(111)
    cases = [
        # (in_f, out_f, n_bits, block_size, mode, has_bias)
        (128, 67, 4, 64, "rht_lm", True),
        (256, 73, 4, 128, "rht_lm", False),
        (512, 65, 4, 256, "rht_lm", True),
        (128, 64, 4, 32, "rht_lm", False),
        (128, 69, 3, 64, "rht_lm", True),
        (256, 65, 3, 128, "rht_uniform", False),
        (128, 71, 6, 64, "rht_uniform", True),
        (256, 64, 6, 128, "uniform", False),
        (128, 64, 8, 64, "uniform", True),
        (256, 67, 8, 128, "uniform", False),
        # Unaligned in_features (RHT zero-pads on the fly inside fused kernel!)
        (96, 73, 4, 64, "rht_lm", True),
        (100, 69, 6, 64, "rht_uniform", True),
        (96, 65, 3, 64, "rht_lm", False),
    ]

    # 1. Native C++17 CPU vs PyTorch fallback (exact FP32 parity)
    if load_native_tq_cpu_lib() is not None:
        for in_f, out_f, nb, blk, mode, has_bias in cases:
            lin = nn.Linear(in_f, out_f, bias=has_bias).eval()
            pk = PackedTQLinear.from_linear(lin, n_bits=nb, block_size=blk, mode=mode, seed=42)
            for M in (1, 3, 9):
                x = torch.randn(M, in_f)
                y_nat = pk(x)
                assert pk._last_backend == "cpu_native_gemv"
                os.environ["COHERENCE_DISABLE_NATIVE_TQ_CPU"] = "1"
                try:
                    y_fb = pk(x)
                    assert pk._last_backend == "pytorch_fallback"
                finally:
                    os.environ.pop("COHERENCE_DISABLE_NATIVE_TQ_CPU", None)
                diff = float((y_nat - y_fb).abs().max().item())
                assert diff < 1e-4, f"CPU native mismatch {(in_f, out_f, nb, blk, mode, M)}: {diff}"

    # 2. Native Apple Silicon Metal MSL (M <= 4 fused GEMV + M > 4 fused RHT & tile unpack) across FP32/FP16/BF16!
    if has_metal_tq():
        dev = torch.device("mps")
        for dt, tol in ((torch.float32, 1e-4), (torch.float16, 1e-3), (torch.bfloat16, 2e-2)):
            for in_f, out_f, nb, blk, mode, has_bias in cases:
                lin = nn.Linear(in_f, out_f, bias=has_bias).to(device=dev, dtype=dt).eval()
                pk = PackedTQLinear.from_linear(lin, n_bits=nb, block_size=blk, mode=mode, seed=42)
                w_ref = pk.dequantize_full_weight(dtype=torch.float32)
                b_ref = pk.bias.float() if pk.bias is not None else None
                for M, exp_backend in ((1, "metal_gemv"), (3, "metal_gemv"), (12, "metal_tile")):
                    x = torch.randn(M, in_f, device=dev, dtype=dt)
                    with torch.inference_mode():
                        y_m = pk(x)
                        assert pk._last_backend == exp_backend
                        y_ref = F.linear(x.float(), w_ref, b_ref)
                    if dt == torch.float32:
                        err = float((y_m.float() - y_ref).abs().max().item())
                    else:
                        err = float((y_m.float() - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item())
                    assert err < tol, f"Metal mismatch {(dt, in_f, out_f, nb, blk, mode, M)}: {err}"
