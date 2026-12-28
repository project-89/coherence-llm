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

        # Resident bytes MUST match theoretical formula (for aligned dims; for unaligned RHT matches padded)
        if mode.startswith("rht") or (in_f % blk == 0):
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
