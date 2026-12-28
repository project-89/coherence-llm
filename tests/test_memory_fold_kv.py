"""Tests for FoldKVCache, 3-bit KIVI, clean IR radar, Semantic IVF, 64K re-basing, and HF parity."""

from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from coherence_llm.memory import (
    FoldKVCache,
    FoldKVConfig,
    SphericalIVFIndex,
    apply_rope,
    attach_fold_memory,
    invert_rope,
    pack_kivi_groupwise,
    quantize_4bit_clean,
    rope_cos_sin,
    unpack_kivi_groupwise,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(20)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(21)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return LlamaForCausalLM(cfg).eval()


def test_rope_exact_invertibility_full_and_partial() -> None:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
    pos = torch.arange(0, 48, dtype=torch.float32)
    # Full rotary
    c, s = rope_cos_sin(inv_freq, pos, head_dim=16)
    x = torch.randn(1, 2, 48, 16)
    rec = invert_rope(apply_rope(x, c.view(1, 1, 48, 16), s.view(1, 1, 48, 16)), c.view(1, 1, 48, 16), s.view(1, 1, 48, 16))
    assert float((rec - x).abs().max().item()) < 1e-5

    # Partial rotary (16 rotary + 16 NoPE)
    c_p, s_p = rope_cos_sin(inv_freq, pos)
    x_p = torch.randn(1, 2, 48, 32)
    y_p = apply_rope(x_p, c_p.view(1, 1, 48, 16), s_p.view(1, 1, 48, 16))
    assert float((y_p[..., 16:] - x_p[..., 16:]).abs().max().item()) == 0.0
    rec_p = invert_rope(y_p, c_p.view(1, 1, 48, 16), s_p.view(1, 1, 48, 16))
    assert float((rec_p - x_p).abs().max().item()) < 1e-5


def test_clean_4bit_ir_mask_zero_uv_leak_and_kivi_compression() -> None:
    mask = torch.zeros(32, dtype=torch.bool)
    mask[8:16] = True
    mask[24:32] = True
    x = torch.randn(1, 4, 10, 32) * 5.0
    q = quantize_4bit_clean(x, mask=mask, mode="nearest")
    assert float(q[..., ~mask].abs().max().item()) == 0.0
    # Active IR dims should be closely approximated
    ir_err = float((q[..., mask] - x[..., mask]).abs().mean().item())
    assert ir_err < 1.0

    # Real 3-bit KIVI compression saves substantial bytes vs BF16
    k = torch.randn(1, 4, 128, 32)
    v = torch.randn(1, 4, 128, 32)
    qb = pack_kivi_groupwise(k, v, n_bits=3, group_size=64, offload_to_cpu=True)
    native_bf16 = k.numel() * 2 * 2
    assert qb.theoretical_packed_bytes < native_bf16 / 3.5
    kr, vr = unpack_kivi_groupwise(qb, dtype=torch.float32)
    assert kr.shape == k.shape and vr.shape == v.shape
    assert float(torch.nn.functional.cosine_similarity(k.flatten(), kr.flatten(), dim=0).item()) > 0.96
    assert float(torch.nn.functional.cosine_similarity(v.flatten(), vr.flatten(), dim=0).item()) > 0.96


def test_exact_parity_against_stock_hf_qwen3_and_llama() -> None:
    """When cold_bits=None and k_unfold >= all blocks, FoldKVCache MUST match stock HF exactly."""
    for model in (_tiny_qwen3(), _tiny_llama()):
        prompt = torch.randint(0, 128, (1, 96))
        next_toks = torch.randint(0, 128, (1, 4))
        full = torch.cat([prompt, next_toks], dim=1)

        with torch.inference_mode():
            ref_logits = model(input_ids=full, use_cache=False).logits

        # Run streaming prefill + 4 incremental decode steps with lossless unfold-all FoldKVCache
        cfg = FoldKVConfig(
            block_size=16,
            sink_tokens=4,
            window_size=32,
            k_unfold=64,         # >= all archived blocks (4 blocks)
            cold_bits=None,      # exact lossless cold shadow
            rebase_positions=False,
        )
        with attach_fold_memory(model, cfg) as cache:
            with torch.inference_mode():
                out_pre = model(input_ids=prompt, past_key_values=cache, use_cache=True)
                dec_logits = []
                for step in range(4):
                    tok = next_toks[:, step : step + 1]
                    out_d = model(input_ids=tok, past_key_values=cache, use_cache=True)
                    dec_logits.append(out_d.logits)
            assert cache.get_layer(0).num_archived_blocks >= 3

        got_all = torch.cat([out_pre.logits] + dec_logits, dim=1)
        max_diff = float((got_all - ref_logits).abs().max().item())
        assert max_diff < 1e-4, f"Exact unfold-all parity failed on {type(model).__name__}: max_diff={max_diff}"


def test_streaming_ivf_and_rebased_generate_end_to_end() -> None:
    model = _tiny_qwen3()
    prompt = torch.randint(1, 128, (1, 160))  # reserve token 0 as pad_token_id=0

    # 1. Standard M7+M8 3-bit KIVI + clean IR radar + Semantic IVF
    cfg_ivf = FoldKVConfig(
        block_size=8,
        sink_tokens=4,
        window_size=24,
        k_unfold=4,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        index_mode="ivf",
        ivf_clusters=6,
        ivf_nprobe=2,
        rebase_positions=False,
    )
    with attach_fold_memory(model, cfg_ivf) as cache:
        with torch.inference_mode():
            gen = model.generate(
                input_ids=prompt,
                past_key_values=cache,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=0,
            )
        assert gen.shape == (1, 166)
        stats = cache.memory_stats()
        assert stats["archived_blocks_per_layer"] >= 15
        assert stats["hot_compression_ratio"] > 2.5
        assert stats["whole_cache_compression_ratio"] > 1.4
        assert cache.get_layer(0).last_ivf_scanned_nodes < cache.get_layer(0).num_archived_blocks

    # 2. Gate 17D Window-Anchored Content-Frame Position Re-Basing
    cfg_rebase = FoldKVConfig(
        block_size=8,
        sink_tokens=4,
        window_size=24,
        k_unfold=4,
        cold_bits=3,
        rebase_positions=True,
    )
    with attach_fold_memory(model, cfg_rebase) as cache_re:
        with torch.inference_mode():
            gen_re = model.generate(
                input_ids=prompt,
                past_key_values=cache_re,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=0,
            )
        assert gen_re.shape == (1, 166)
        assert cache_re.memory_stats()["rebase_positions"] is True


def test_pure_hf_cache_without_hooks_and_spherical_ivf_unit() -> None:
    """FoldKVCache also works cleanly as a bare HF Cache without any model hooks attached."""
    model = _tiny_llama()
    cache = FoldKVCache.from_model(model, block_size=8, sink_tokens=4, window_size=16, cold_bits=3)
    prompt = torch.randint(0, 128, (1, 48))
    with torch.inference_mode():
        out = model(input_ids=prompt, past_key_values=cache, use_cache=True)
        assert out.logits.shape == (1, 48, 128)
        assert cache.get_seq_length() == 48
        assert cache.get_layer(0).num_archived_blocks >= 3

    # Direct SphericalIVFIndex unit test
    X = torch.randn(4, 64, 16)
    ivf = SphericalIVFIndex.build(X, num_clusters=8, n_iters=8)
    q = torch.randn(4, 2, 5, 16)
    mask, scanned = ivf.probe(q, n_probe=2)
    assert mask.shape == (4, 5, 64)
    assert scanned < 64.0


def test_depth_adaptive_ir_envelope_and_seam_halo_end_to_end() -> None:
    """Verify depth_adaptive_ir (early Pre-RoPE IR envelope + deep 4-bit centroid) + zero-cost seam halo."""
    torch.manual_seed(17)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    prompt = torch.randint(1, 128, (1, 120))  # reserve token 0 as pad_token_id=0

    for rebase in (False, True):
        cfg = FoldKVConfig(
            block_size=8,
            sink_tokens=4,
            window_size=24,
            k_unfold=3,
            cold_bits=3,
            radar_mode="depth_adaptive_ir",
            envelope_layer_frac=0.34,
            envelope_bits=4,
            seam_halo=3,
            rebase_positions=rebase,
        )
        with attach_fold_memory(model, cfg) as cache:
            with torch.inference_mode():
                gen = model.generate(
                    input_ids=prompt,
                    past_key_values=cache,
                    max_new_tokens=5,
                    do_sample=False,
                    pad_token_id=0,
                )
            assert gen.shape == (1, 125)
            # Layers 0, 1, 2 (ceil(6 * 0.34) == 3) use Pre-RoPE IR Envelope; layers 3, 4, 5 use 4-bit centroid
            assert [cache.get_layer(i).use_ir_envelope for i in range(6)] == [True, True, True, False, False, False]
            l0 = cache.get_layer(0)
            l5 = cache.get_layer(5)
            assert l0.num_archived_blocks >= 8
            # Zero UV leak on both lab-frame mean-pos envelope and content-frame envelope
            uv_mask = ~l0.ir_mask
            if bool(uv_mask.any()):
                assert float(l0.radar_box_min[0][..., uv_mask].abs().max().item()) == 0.0
                assert float(l0.radar_box_max[0][..., uv_mask].abs().max().item()) == 0.0
                assert float(l0.radar_box_min_pre[0][..., uv_mask].abs().max().item()) == 0.0
                assert float(l0.radar_box_max_pre[0][..., uv_mask].abs().max().item()) == 0.0
            # Honest byte accounting: envelope layer costs exactly 2x centroid layer at 4-bit
            assert l0.memory_bytes()["radar_bytes"] == 2 * l5.memory_bytes()["radar_bytes"]
            # Halo deduplication on adjacent blocks [1, 2]: total span = 2*(8+6)=28, unique valid = (16+6)=22
            adj = torch.tensor([[[[1, 2]], [[1, 2]]]], dtype=torch.long)  # [1, 2, 1, 2]
            _, _, keep = l0.unfold_blocks_with_halo(adj, halo=3, device=torch.device("cpu"), dtype=torch.float32)
            assert int(keep[0, 0, 0].sum().item()) == 22


def test_rebased_all_blocks_lossless_halo_identity_and_negative_crop_and_storage() -> None:
    """P0.2 + P1.3 + P1.6b regression: gap-free rebased halo identity, negative crop, sink storage, zero duplicate cold."""
    torch.manual_seed(2027)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist = torch.randint(0, 128, (1, 100))

    # 1. Lossless all-blocks-selected halo invariance under rebase_positions=True for L_q=1 and L_q=10!
    for q_len in (1, 10):
        q = torch.randint(0, 128, (1, q_len))
        outs = {}
        for halo in (0, 4):
            cfg = FoldKVConfig(
                block_size=8,
                sink_tokens=4,
                window_size=24,
                k_unfold=99,        # Select ALL archived blocks -> halo adds ONLY duplicates & boundary clips
                cold_bits=None,     # Lossless cold storage
                radar_mode="depth_adaptive_ir",
                seam_halo=halo,
                rebase_positions=True,
            )
            with attach_fold_memory(model, cfg) as cache:
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=cache, use_cache=True)
                    outs[halo] = model(input_ids=q, past_key_values=cache, use_cache=True).logits
                if halo == 4 and q_len == 1:
                    l0 = cache.get_layer(0)
                    # Zero duplicate cold archive under rebase_positions=True
                    assert len(l0.cold_blocks) == 0 and len(l0.cold_blocks_pre) >= 8
                    # Sink slice must NOT retain oversized prefill backing storage
                    assert l0.k_sink is not None
                    assert l0.k_sink.untyped_storage().nbytes() == l0.k_sink.numel() * l0.k_sink.element_size()
                    # Honest memory stats expose both packed and resident metadata
                    ms = cache.memory_stats()
                    assert ms["radar_resident_mib"] > 0.0
                    assert ms["total_resident_mib"] >= ms["cold_resident_mib"]
                    # Negative crop(-1) removes 1 token from the tail instead of resetting to 0
                    seq_before = cache.get_seq_length()
                    cache.crop(-1)
                    assert cache.get_seq_length() == seq_before - 1
        diff = float((outs[0] - outs[4]).abs().max().item())
        assert diff < 1e-5, f"Rebased all-blocks halo invariance broken (L_q={q_len}): max diff={diff}"

    # 2. Default envelope_layer_frac (1/3) matches ceil(28/3) == 10 on 28-layer models
    c28 = FoldKVCache(num_layers=28, head_dim=128, config=FoldKVConfig(radar_mode="depth_adaptive_ir"))
    assert sum(1 for i in range(28) if c28.get_layer(i).use_ir_envelope) == 10


def test_v05_bitpack_arena_cpp_native_and_dense_first_layers() -> None:
    """Verify exact bit-packing, resident==packed floor, C++17 native 3-bit unpack, micro-tiling, and dense_first_layers."""
    import tempfile
    from coherence_llm.memory import (
        LivingCache,
        PackedKIVIArena,
        bitpack_last_dim,
        bitunpack_last_dim,
        pack_kivi_groupwise,
        unpack_kivi_groupwise,
    )
    from coherence_llm.memory.native_kivi import load_native_kivi_lib, unpack_kivi3_arena_cpu_native

    # 1. Exact bit-packing round-trip across n_bits in (1, 2, 3, 4, 8) and arbitrary d_h
    torch.manual_seed(11)
    for nb in (1, 2, 3, 4, 8):
        qmax = (1 << nb) - 1
        for dh in (16, 20, 64, 128):
            codes = torch.randint(0, qmax + 1, (2, 4, 32, dh), dtype=torch.uint8)
            packed = bitpack_last_dim(codes, nb)
            unpacked = bitunpack_last_dim(packed, nb, dh)
            assert torch.equal(codes, unpacked), f"Bitpack round-trip failed for nb={nb}, dh={dh}"

    # 2. Resident cold bytes match theoretical packed bytes (exact 3.0 bits/elem for dh=128!)
    k = torch.randn(1, 8, 32, 128)
    v = torch.randn(1, 8, 32, 128)
    blk = pack_kivi_groupwise(k, v, n_bits=3, group_size=64, offload_to_cpu=True, bit_pack=True)
    assert blk.bit_packed is True
    assert blk.resident_tensor_bytes == blk.theoretical_packed_bytes
    k_rec, v_rec = unpack_kivi_groupwise(blk, device="cpu", dtype=torch.float32)
    assert k_rec.shape == k.shape and v_rec.shape == v.shape

    # 3. Contiguous PackedKIVIArena + C++17 native 3-bit unpack exact parity against PyTorch
    arena = PackedKIVIArena()
    for _ in range(10):
        arena.append(pack_kivi_groupwise(torch.randn(1, 4, 32, 128), torch.randn(1, 4, 32, 128), n_bits=3, group_size=32, offload_to_cpu=True, bit_pack=True))
    assert len(arena) == 10
    assert arena.occupied_tensor_bytes() == arena.theoretical_packed_bytes()
    assert arena.resident_tensor_bytes() == arena.allocated_tensor_bytes()
    assert arena.resident_tensor_bytes() > arena.occupied_tensor_bytes()  # capacity=16 > count=10 slack accounted honestly
    uniq = torch.tensor([1, 4, 7, 9], dtype=torch.long)
    native_lib = load_native_kivi_lib()
    if native_lib is not None:
        nk, nv = unpack_kivi3_arena_cpu_native(
            arena.k_codes, arena.k_min, arena.k_scale,  # type: ignore[arg-type]
            arena.v_codes, arena.v_min, arena.v_scale,  # type: ignore[arg-type]
            uniq, n_tok=32, d_h=128,
        ) or (None, None)
        assert nk is not None and nv is not None
        for ui, bid in enumerate(uniq.tolist()):
            rk, rv = unpack_kivi_groupwise(arena[bid], device="cpu", dtype=torch.float32)
            assert float((nk[:, :, ui] - rk).abs().max().item()) < 1e-6
            assert float((nv[:, :, ui] - rv).abs().max().item()) < 1e-6

    # 4. dense_first_layers=2 exactness + micro-tiled prefill (L_c > 32) + LivingCache round-trip
    torch.manual_seed(99)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist = torch.randint(0, 128, (1, 140))  # Triggers L_c=40+ micro-tiling & block eviction
    q = torch.randint(0, 128, (1, 6))

    # All-dense dense_first_layers=4 must match stock HF DynamicCache exactly!
    with torch.inference_mode():
        ref_out = model(input_ids=torch.cat([hist, q], dim=1), use_cache=False).logits[:, -6:, :]
    cfg_all_dense = FoldKVConfig(block_size=8, sink_tokens=4, window_size=24, k_unfold=4, cold_bits=3, dense_first_layers=4)
    with attach_fold_memory(model, cfg_all_dense) as c_dense:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_dense, use_cache=True)
            got_dense = model(input_ids=q, past_key_values=c_dense, use_cache=True).logits
        assert all(c_dense.get_layer(i).num_archived_blocks == 0 for i in range(4))
    assert float((ref_out - got_dense).abs().max().item()) < 1e-4

    # Hybrid dense_first_layers=2 + bit-packed layers 2..3 + LivingCache exact resume
    cfg_hyb = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=24, k_unfold=4, cold_bits=3,
        radar_mode="depth_adaptive_ir", seam_halo=4, dense_first_layers=2, rebase_positions=True,
    )
    with attach_fold_memory(model, cfg_hyb) as c_hyb:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_hyb, use_cache=True)
        assert c_hyb.get_layer(0).is_dense_override and c_hyb.get_layer(0).num_archived_blocks == 0
        assert c_hyb.get_layer(1).is_dense_override and c_hyb.get_layer(1).num_archived_blocks == 0
        assert (not c_hyb.get_layer(2).is_dense_override) and c_hyb.get_layer(2).num_archived_blocks >= 8
        with tempfile.TemporaryDirectory() as td:
            p, _ = LivingCache.save(c_hyb, f"{td}/hyb.lcache")
            c_reloaded = LivingCache.load(p, device="cpu", verify=True)
        with torch.inference_mode():
            logits_live = model(input_ids=q, past_key_values=c_hyb, use_cache=True).logits
    with attach_fold_memory(model, c_reloaded):
        with torch.inference_mode():
            logits_rel = model(input_ids=q, past_key_values=c_reloaded, use_cache=True).logits
    assert float((logits_live - logits_rel).abs().max().item()) < 1e-5


def test_v051_autodense_bands_and_pr_adaptive_k_causal_invariance() -> None:
    """Verify auto-dense band selection, PR adaptive-k widening, exact causal/batch invariance, and LivingCache resume."""
    import tempfile
    import torch.nn.functional as F
    from coherence_llm.living.anatomy_bands import BandDiscoveryReport
    from coherence_llm.memory import LivingCache, select_dense_layers_from_bands

    # 1. Pure-geometry dense-layer band selector strategies
    rep = BandDiscoveryReport(
        num_layers=28,
        q2_layers=(2, 8, 14, 15),
        q3_layers=(19, 20, 22, 24),
        q2_hits=(4, 4, 4, 4),
        q2_scores=(1.8, 3.4, 2.5, 2.1),
        q3_scores=(1.2, 0.9, 0.8, 1.1),
        head_agg="top2",
        discover_sec=0.5,
    )
    assert select_dense_layers_from_bands(rep, max_dense_layers=2, strategy="anchor0_top_q2") == (0, 8)
    assert select_dense_layers_from_bands(rep, max_dense_layers=2, strategy="top_q2") == (8, 14)
    assert select_dense_layers_from_bands(rep, max_dense_layers=2, strategy="earliest_q2") == (0, 2)
    assert select_dense_layers_from_bands(rep, max_dense_layers=0) == ()

    # 2. Direct unit check of PR adaptive-k: sharp peak -> k_unfold, flat scores -> widens toward adaptive_k_max
    cfg_pr = FoldKVConfig(
        block_size=4, sink_tokens=2, window_size=4, k_unfold=2,
        adaptive_k_max=6, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
        cold_bits=None, radar_mode="ir_centroid_clean", rebase_positions=True,
    )
    cache_pr = FoldKVCache(num_layers=1, head_dim=8, config=cfg_pr)
    ly = cache_pr.get_layer(0)
    torch.manual_seed(7)
    # Archive 8 distinct blocks so n_b = 8 > adaptive_k_max = 6
    base_k = F.normalize(torch.randn(1, 2, 38, 8), dim=-1)
    # Make block 0 point sharply along dim 0
    base_k[:, :, 2:6, :] = 0.0
    base_k[:, :, 2:6, 0] = 8.0
    ly.append_tokens(base_k, torch.randn(1, 2, 38, 8), k_pre=base_k)
    assert ly.num_archived_blocks >= 7

    # Sharp query strongly aligned with block 0 -> low PR -> stays at k_unfold=2
    q_sharp = torch.zeros(1, 2, 1, 8)
    q_sharp[:, :, :, 0] = 6.0
    tb_s, bv_s = ly.select_blocks_adaptive(q_sharp, q_pre=q_sharp, scaling=1.0)
    assert bv_s is not None
    assert int(bv_s.sum(dim=-1).max().item()) == 2, f"Expected sharp query to keep k=2, got {bv_s.sum(dim=-1)}"

    # Flat/zero query -> uniform scores -> PR = 6 -> widens to adaptive_k_max=6
    q_flat = torch.zeros(1, 2, 1, 8)
    tb_f, bv_f = ly.select_blocks_adaptive(q_flat, q_pre=q_flat, scaling=1.0)
    assert bv_f is not None
    assert int(bv_f.sum(dim=-1).min().item()) == 6, f"Expected flat query to widen to k=6, got {bv_f.sum(dim=-1)}"

    # 3. End-to-end tiny Qwen3 model:
    #    (a) non-contiguous auto dense_layers=(0, 3) via band_report
    #    (b) exact causal prefix invariance (chunk vs token-by-token) for BOTH lab & rebased AND halo=0 & halo=2
    #    (c) exact batch-row independence (0.0 diff when row 0 runs solo vs batched with row 1)
    #    (d) LivingCache save/load exact resume parity!
    torch.manual_seed(123)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    tiny_rep = BandDiscoveryReport(
        num_layers=4, q2_layers=(1, 3), q3_layers=(2, 3),
        q2_hits=(4, 4), q2_scores=(1.1, 2.9), q3_scores=(0.8, 1.2),
        head_agg="top2", discover_sec=0.01,
    )

    hist = torch.randint(0, 128, (1, 76))  # 4 sinks + 7*8 archived + 16 window (no mid-chunk eviction on +6 query)
    q_chunk = torch.randint(0, 128, (1, 6))

    for rebase in (False, True):
        for halo in (0, 2):
            fcfg = FoldKVConfig(
                block_size=8, sink_tokens=4, window_size=16, k_unfold=2,
                adaptive_k_max=5, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
                adaptive_k_prefill=True, cold_bits=3,
                radar_mode="depth_adaptive_ir", seam_halo=halo, rebase_positions=rebase,
            )
            # Chunked suffix forward
            with attach_fold_memory(
                model, fcfg, auto_dense_layers=2, band_report=tiny_rep, dense_band_strategy="anchor0_top_q2"
            ) as c_chunk:
                assert c_chunk.get_layer(0).is_dense_override
                assert not c_chunk.get_layer(1).is_dense_override
                assert not c_chunk.get_layer(2).is_dense_override
                assert c_chunk.get_layer(3).is_dense_override
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=c_chunk, use_cache=True)
                    logits_chunk = model(input_ids=q_chunk, past_key_values=c_chunk, use_cache=True).logits
                st = c_chunk.memory_stats()
                assert st["dense_layers"] == [0, 3]
                assert st["adaptive_k_max"] == 5
                assert st["last_adaptive_k_mean"] >= 2.0

            # Token-by-token suffix forward (must match chunked forward to FP32 roundoff!)
            with attach_fold_memory(
                model, fcfg, auto_dense_layers=2, band_report=tiny_rep, dense_band_strategy="anchor0_top_q2"
            ) as c_tok:
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=c_tok, use_cache=True)
                    tok_outs = []
                    for ti in range(q_chunk.shape[1]):
                        tok_outs.append(
                            model(input_ids=q_chunk[:, ti : ti + 1], past_key_values=c_tok, use_cache=True).logits
                        )
                    logits_tok = torch.cat(tok_outs, dim=1)
            diff = float((logits_chunk - logits_tok).abs().max().item())
            assert diff < 1e-5, f"Adaptive-k causal invariance failed (rebase={rebase}, halo={halo}): diff={diff}"

    # Batch-row independence check (batch=2 vs solo batch=1)
    hist_b2 = torch.cat([hist, torch.randint(0, 128, (1, 76))], dim=0)
    q_b2 = torch.cat([q_chunk, torch.randint(0, 128, (1, 6))], dim=0)
    fcfg_b = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2,
        adaptive_k_max=5, adaptive_k_pr_gain=1.5, adaptive_k_temp=1.0,
        cold_bits=3, radar_mode="depth_adaptive_ir", seam_halo=2,
        dense_layers=(0, 3), rebase_positions=True,
    )
    with attach_fold_memory(model, fcfg_b) as c_solo:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_solo, use_cache=True)
            out_solo = model(input_ids=q_chunk, past_key_values=c_solo, use_cache=True).logits
    with attach_fold_memory(model, fcfg_b) as c_bat:
        with torch.inference_mode():
            model(input_ids=hist_b2, past_key_values=c_bat, use_cache=True)
            out_bat = model(input_ids=q_b2, past_key_values=c_bat, use_cache=True).logits
    b_diff = float((out_solo - out_bat[:1]).abs().max().item())
    assert b_diff < 1e-5, f"Adaptive-k batch independence failed: diff={b_diff}"

    # LivingCache persistence check with non-contiguous dense_layers + adaptive_k_max
    with attach_fold_memory(model, fcfg_b) as c_live:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_live, use_cache=True)
        with tempfile.TemporaryDirectory() as td:
            p, _ = LivingCache.save(c_live, f"{td}/adapt.lcache")
            c_rel = LivingCache.load(p, device="cpu", verify=True)
        with torch.inference_mode():
            out_live = model(input_ids=q_chunk, past_key_values=c_live, use_cache=True).logits
    assert c_rel.fold_config.dense_layers == (0, 3)
    assert c_rel.fold_config.adaptive_k_max == 5
    with attach_fold_memory(model, c_rel):
        with torch.inference_mode():
            out_rel = model(input_ids=q_chunk, past_key_values=c_rel, use_cache=True).logits
    assert float((out_live - out_rel).abs().max().item()) < 1e-5


def test_r2_ivf_causal_and_batch_invariance() -> None:
    """P1-01 regression: IVF fallback is strictly per-(b, h, q), chunk-invariant, and batch-row independent."""
    torch.manual_seed(123)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    torch.manual_seed(1)
    hist = torch.randint(0, 128, (1, 108))
    fcfg = FoldKVConfig(
        block_size=8,
        sink_tokens=4,
        window_size=16,
        k_unfold=2,
        adaptive_k_max=3,
        adaptive_k_prefill=True,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        index_mode="ivf",
        ivf_clusters=3,
        ivf_nprobe=1,
        rebase_positions=True,
    )

    # 1. Exact Astra P1-01 repro: suffix [23, 15] vs [23, 62] must give 0.0 diff on first suffix token!
    outs_first = []
    for second_tok in (15, 62):
        suf = torch.tensor([[23, second_tok]], dtype=torch.long)
        with attach_fold_memory(model, fcfg) as cache:
            with torch.inference_mode():
                model(input_ids=hist, past_key_values=cache, use_cache=True)
                logits = model(input_ids=suf, past_key_values=cache, use_cache=True).logits
            outs_first.append(logits[:, 0, :])
    diff_future = float((outs_first[0] - outs_first[1]).abs().max().item())
    assert diff_future < 1e-6, f"IVF future-token leakage detected: diff={diff_future}"

    # 2. Batch-row independence under IVF (batch=2 vs solo batch=1)
    hist2 = torch.cat([hist, torch.randint(0, 128, (1, 108))], dim=0)
    suf_solo = torch.tensor([[23, 15]], dtype=torch.long)
    suf_b2 = torch.tensor([[23, 15], [44, 99]], dtype=torch.long)
    with attach_fold_memory(model, fcfg) as c_b2:
        with torch.inference_mode():
            model(input_ids=hist2, past_key_values=c_b2, use_cache=True)
            logits_b2 = model(input_ids=suf_b2, past_key_values=c_b2, use_cache=True).logits
    with attach_fold_memory(model, fcfg) as c_s1:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_s1, use_cache=True)
            logits_s1 = model(input_ids=suf_solo, past_key_values=c_s1, use_cache=True).logits
    diff_batch = float((logits_b2[:1] - logits_s1).abs().max().item())
    assert diff_batch < 1e-5, f"IVF batch independence failed: diff={diff_batch}"

    # 3. Anchor-doubling IVF exact parity across streaming vs LivingCache reload & chunk-vs-token
    import tempfile
    from coherence_llm.memory import LivingCache

    with attach_fold_memory(model, fcfg) as c_live:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_live, use_cache=True)
        with tempfile.TemporaryDirectory() as td:
            p, _ = LivingCache.save(c_live, f"{td}/ivf.lcache")
            c_rel = LivingCache.load(p, device="cpu", verify=True)
        with torch.inference_mode():
            out_live = model(input_ids=suf_solo, past_key_values=c_live, use_cache=True).logits
    with attach_fold_memory(model, c_rel):
        with torch.inference_mode():
            out_rel = model(input_ids=suf_solo, past_key_values=c_rel, use_cache=True).logits
    assert float((out_live - out_rel).abs().max().item()) < 1e-5


def test_r2_eviction_boundary_chunk_vs_token_invariance() -> None:
    """P1-02 regression: chunk-vs-token invariance holds across W+B eviction boundaries and micro-tiling."""
    torch.manual_seed(123)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    torch.manual_seed(7)
    hist = torch.randint(0, 128, (1, 76))
    q_cross = torch.randint(0, 128, (1, 12))  # Crosses W+B eviction boundary mid-chunk at token 8!

    for rebase in (False, True):
        for halo in (0, 2):
            fcfg = FoldKVConfig(
                block_size=8,
                sink_tokens=4,
                window_size=16,
                k_unfold=2,
                adaptive_k_max=5,
                adaptive_k_prefill=True,
                cold_bits=3,
                radar_mode="depth_adaptive_ir",
                seam_halo=halo,
                dense_layers=(0, 3),
                rebase_positions=rebase,
            )
            with attach_fold_memory(model, fcfg) as c_chunk:
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=c_chunk, use_cache=True)
                    logits_chunk = model(input_ids=q_cross, past_key_values=c_chunk, use_cache=True).logits
            with attach_fold_memory(model, fcfg) as c_tok:
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=c_tok, use_cache=True)
                    tok_parts = [
                        model(input_ids=q_cross[:, ti : ti + 1], past_key_values=c_tok, use_cache=True).logits
                        for ti in range(q_cross.shape[1])
                    ]
                    logits_tok = torch.cat(tok_parts, dim=1)
            diff = float((logits_chunk - logits_tok).abs().max().item())
            assert diff < 1e-5, f"Crossing-eviction invariance failed (rebase={rebase}, halo={halo}): diff={diff}"

    # Also exercise multi-tile _micro_tiled_unfolded_fallback (L_c = 40 > Q_TILE = 32)
    fcfg_mt = FoldKVConfig(
        block_size=40, sink_tokens=4, window_size=40, k_unfold=2,
        cold_bits=3, radar_mode="depth_adaptive_ir", seam_halo=4, rebase_positions=True,
    )
    seq_mt = torch.randint(0, 128, (1, 168))
    with attach_fold_memory(model, fcfg_mt) as c_mt_chunk:
        with torch.inference_mode():
            out_mt_c = model(input_ids=seq_mt, past_key_values=c_mt_chunk, use_cache=True).logits
    with attach_fold_memory(model, fcfg_mt) as c_mt_half:
        with torch.inference_mode():
            p1 = model(input_ids=seq_mt[:, :128], past_key_values=c_mt_half, use_cache=True).logits
            p2 = model(input_ids=seq_mt[:, 128:], past_key_values=c_mt_half, use_cache=True).logits
            out_mt_h = torch.cat([p1, p2], dim=1)
    assert float((out_mt_c - out_mt_h).abs().max().item()) < 1e-5


def test_r2_padded_attention_mask_fail_closed() -> None:
    """P1-03 regression: global FoldKVCache rejects padded attention_mask fail-closed without mutating cache."""
    import pytest

    model = _tiny_qwen3()
    fcfg = FoldKVConfig(block_size=8, sink_tokens=4, window_size=16, k_unfold=2, cold_bits=3, dense_layers=(0,))
    x = torch.randint(0, 128, (2, 12))
    m_ones = torch.ones((2, 12), dtype=torch.long)
    m_left = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1] * 12], dtype=torch.long)
    m_right = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1] * 12], dtype=torch.long)

    # All-ones (unpadded) attention_mask succeeds cleanly
    with attach_fold_memory(model, fcfg) as c_ok:
        with torch.inference_mode():
            out_ok = model(input_ids=x, attention_mask=m_ones, past_key_values=c_ok, use_cache=True)
        assert out_ok.logits.shape == (2, 12, 128)
        assert c_ok.get_seq_length() == 12

    # Left-padded and right-padded masks fail closed BEFORE mutating layer caches
    for bad_mask in (m_left, m_right):
        with attach_fold_memory(model, fcfg) as c_bad:
            with pytest.raises(ValueError, match="attention_mask"):
                with torch.inference_mode():
                    model(input_ids=x, attention_mask=bad_mask, past_key_values=c_bad, use_cache=True)
            assert c_bad.get_seq_length() == 0

    # Astra R2 Repro A: post-eviction padding on compressed history MUST fail closed BEFORE advancing cache!
    torch.manual_seed(31)
    fcfg_ev = FoldKVConfig(block_size=8, sink_tokens=4, window_size=16, k_unfold=2, cold_bits=3)
    hist_ev = torch.randint(1, 128, (1, 76))
    extra_ev = torch.tensor([[0, 5, 6]], dtype=torch.long)
    mask_ev = torch.ones((1, 79), dtype=torch.long)
    mask_ev[0, 76] = 0
    with attach_fold_memory(model, fcfg_ev) as c_ev:
        with torch.inference_mode():
            model(input_ids=hist_ev, past_key_values=c_ev, use_cache=True)
        assert [c_ev.get_layer(0).get_seq_length(), c_ev.get_layer(1).get_seq_length()] == [76, 76]
        with pytest.raises(ValueError, match="attention_mask"):
            with torch.inference_mode():
                model(input_ids=extra_ev, attention_mask=mask_ev, past_key_values=c_ev, use_cache=True)
        assert [c_ev.get_layer(0).get_seq_length(), c_ev.get_layer(1).get_seq_length()] == [76, 76]

    # Astra R2 Repro B: hybrid sliding-first model MUST reject padded mask BEFORE sliding layer 0 mutates cache!
    torch.manual_seed(32)
    hyb_cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        use_sliding_window=True,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
    )
    hyb_model = Qwen3ForCausalLM(hyb_cfg).eval()
    x_retry = torch.randint(1, 128, (2, 2))
    with attach_fold_memory(hyb_model, fcfg_ev) as c_fresh:
        with torch.inference_mode():
            ref_retry = hyb_model(input_ids=x_retry, past_key_values=c_fresh, use_cache=True).logits
    for bad_mask in (m_left, m_right):
        with attach_fold_memory(hyb_model, fcfg_ev) as c_hyb:
            assert not c_hyb.get_layer(0).is_global
            assert c_hyb.get_layer(1).is_global
            with pytest.raises(ValueError, match="attention_mask"):
                with torch.inference_mode():
                    hyb_model(input_ids=x, attention_mask=bad_mask, past_key_values=c_hyb, use_cache=True)
            assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [0, 0]
            # Retrying valid input after rejection MUST match a fresh cache identically (0.0 drift!)
            with torch.inference_mode():
                got_retry = hyb_model(input_ids=x_retry, past_key_values=c_hyb, use_cache=True).logits
            assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [2, 2]
            assert float((got_retry - ref_retry).abs().max().item()) == 0.0


def test_r2_batch_select_repeat_and_hybrid_crop_atomic() -> None:
    """P1-04 regression: batch_select_indices / batch_repeat_interleave transform all tiers; hybrid crop is atomic."""
    import pytest

    torch.manual_seed(31)
    cfg_m = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    h0 = torch.randint(0, 128, (1, 76))
    h1 = torch.randint(0, 128, (1, 76))
    q0 = torch.randint(0, 128, (1, 4))
    q1 = torch.randint(0, 128, (1, 4))

    fcfg = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=3, cold_bits=3,
        radar_mode="depth_adaptive_ir", index_mode="ivf", ivf_clusters=3, ivf_nprobe=2,
        dense_layers=(0,), rebase_positions=True,
    )

    # 1. Swapping batch rows [1, 0] matches fresh prefill of [h1, h0]
    with attach_fold_memory(model, fcfg) as c_swap:
        with torch.inference_mode():
            model(input_ids=torch.cat([h0, h1], dim=0), past_key_values=c_swap, use_cache=True)
            c_swap.batch_select_indices(torch.tensor([1, 0], dtype=torch.long))
            out_swap = model(input_ids=torch.cat([q1, q0], dim=0), past_key_values=c_swap, use_cache=True).logits

    with attach_fold_memory(model, fcfg) as c_ref:
        with torch.inference_mode():
            model(input_ids=torch.cat([h1, h0], dim=0), past_key_values=c_ref, use_cache=True)
            out_ref = model(input_ids=torch.cat([q1, q0], dim=0), past_key_values=c_ref, use_cache=True).logits

    assert float((out_swap - out_ref).abs().max().item()) < 1e-5

    # 2. batch_repeat_interleave(2) matches independent rows cleanly
    with attach_fold_memory(model, fcfg) as c_rep:
        with torch.inference_mode():
            model(input_ids=torch.cat([h1, h0], dim=0), past_key_values=c_rep, use_cache=True)
            c_rep.batch_repeat_interleave(2)
            out_rep = model(input_ids=torch.cat([q1, q1, q0, q0], dim=0), past_key_values=c_rep, use_cache=True).logits
    assert float((out_rep[0] - out_ref[0]).abs().max().item()) < 1e-5
    assert float((out_rep[1] - out_ref[0]).abs().max().item()) < 1e-5
    assert float((out_rep[2] - out_ref[1]).abs().max().item()) < 1e-5
    assert float((out_rep[3] - out_ref[1]).abs().max().item()) < 1e-5

    # 3. Hybrid crop into archived range fails BEFORE mutating dense layer 0!
    with attach_fold_memory(model, fcfg) as c_hyb:
        with torch.inference_mode():
            model(input_ids=h0, past_key_values=c_hyb, use_cache=True)
        assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [76, 76]
        with pytest.raises(ValueError, match="compressed cold archive"):
            c_hyb.crop(32)
        # Zero mutation on failure!
        assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [76, 76]
        # Valid hot-window tail crop works coherently on both layers
        c_hyb.crop(-2)
        assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [74, 74]
        # Explicit full reset crop(0) resets both layers coherently
        c_hyb.crop(0)
        assert [c_hyb.get_layer(0).get_seq_length(), c_hyb.get_layer(1).get_seq_length()] == [0, 0]


def test_r2_asymmetric_v_head_dim_arena_native_triton_and_accounting() -> None:
    """P1-05, P1-07, P2-01 regressions: asymmetric K/V dims, allocated vs occupied memory, fixed select_blocks."""
    from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
    from coherence_llm.memory import PackedKIVIArena
    from coherence_llm.memory.native_kivi import unpack_kivi3_arena_cpu_native
    from coherence_llm.memory.triton_fold_attn import can_use_triton_fold_kivi3

    torch.manual_seed(42)
    for d_k, d_v in ((32, 12), (16, 24), (32, 16)):
        for nb in (3, 4, None):
            arena = PackedKIVIArena()
            blocks = []
            for _ in range(3):
                k = torch.randn(1, 2, 16, d_k)
                v = torch.randn(1, 2, 16, d_v)
                blk = pack_kivi_groupwise(k, v, n_bits=nb, group_size=16, offload_to_cpu=True, bit_pack=True)
                blocks.append(blk)
                arena.append(blk)
            assert arena.head_dim == d_k and arena.v_head_dim == d_v
            assert arena[0].resolved_head_dim() == d_k
            assert arena[0].resolved_v_head_dim() == d_v
            assert arena.allocated_tensor_bytes() >= arena.occupied_tensor_bytes()

            uniq = torch.tensor([0, 2], dtype=torch.long)
            k_u, v_u = arena.unpack_unique(uniq, device=torch.device("cpu"), dtype=torch.float32)
            assert k_u.shape == (1, 2, 2, 16, d_k)
            assert v_u.shape == (1, 2, 2, 16, d_v)
            for ui, bid in enumerate((0, 2)):
                rk, rv = unpack_kivi_groupwise(blocks[bid], device="cpu", dtype=torch.float32)
                assert float((k_u[:, :, ui] - rk).abs().max().item()) == 0.0
                assert float((v_u[:, :, ui] - rv).abs().max().item()) == 0.0

            if nb == 3:
                # Defensive native C++ guard must return None cleanly on asymmetric K/V widths (no over-read!)
                assert unpack_kivi3_arena_cpu_native(
                    arena.k_codes, arena.k_min, arena.k_scale,  # type: ignore[arg-type]
                    arena.v_codes, arena.v_min, arena.v_scale,  # type: ignore[arg-type]
                    uniq, n_tok=16, d_h=d_k,
                ) is None
                assert can_use_triton_fold_kivi3(arena, torch.device("cuda"), d_k) is False

    # P1-07 & P2-A: FoldKVCache.memory_stats exposes occupied, allocated cold/radar, and IVF resident storage
    cfg_acc = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=8, k_unfold=2, adaptive_k_max=5,
        cold_bits=3, index_mode="ivf", ivf_clusters=3, ivf_nprobe=1,
    )
    cache_acc = FoldKVCache(num_layers=1, head_dim=16, config=cfg_acc)
    ly = cache_acc.get_layer(0)
    ly.append_tokens(torch.randn(1, 2, 92, 16), torch.randn(1, 2, 92, 16))
    ms_before_ivf = cache_acc.memory_stats()
    assert ms_before_ivf["cold_occupied_mib"] > 0.0
    assert abs(ms_before_ivf["cold_occupied_mib"] - ms_before_ivf["cold_packed_mib"]) < 1e-9
    assert ms_before_ivf["cold_resident_mib"] > ms_before_ivf["cold_occupied_mib"]  # 10 blocks inside capacity=16 slab
    assert ms_before_ivf["radar_resident_mib"] > ms_before_ivf["radar_occupied_mib"]

    # P2-01: select_blocks() returns strictly fixed k_unfold valid blocks even when adaptive_k_max > k_unfold
    q_zero = torch.zeros(1, 2, 1, 16)
    tb_fixed = ly.select_blocks(q_zero, q_pre=q_zero, scaling=1.0)
    assert tb_fixed.shape == (1, 2, 1, 2)
    ms_after_ivf = cache_acc.memory_stats()
    assert ms_after_ivf["ivf_resident_mib"] > 0.0
    assert ms_after_ivf["total_resident_mib"] > ms_before_ivf["total_resident_mib"]

    # P1-07: FoldCoreArchive reports allocated direct NumPy arrays honestly even in random mode
    arc_rnd = FoldCoreArchive(FoldCoreArchiveConfig(dim=8, radar_mode="random", seed=1))
    acct = arc_rnd.memory_byte_accounting()
    assert acct["hot_radar_index_bytes"] == 0
    assert acct["hot_allocated_arrays_bytes"] > 0


def test_v06_speed_and_pure_geometry_upgrades() -> None:
    """Verify v0.6 zero-sort halo parity, slow-clamp RoPE, rebased_fp16 dense, bath centering, head-sync, decode-lock, and std-calibrated PR."""
    import tempfile
    from coherence_llm.memory import LivingCache, slow_clamp_rope_cos_sin

    # 1. slow_clamp_rope_cos_sin: exact identity on [0, L_nat/2] & strictly positive slow-plane cosine at 1,000,000!
    inv_f = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    L_nat = 32768
    pos_nat = torch.tensor([0.0, 100.0, 8192.0, 16384.0])
    c_raw, s_raw = rope_cos_sin(inv_f, pos_nat)
    c_sc, s_sc = slow_clamp_rope_cos_sin(inv_f, pos_nat, native_max_pos=L_nat)
    assert float((c_raw - c_sc).abs().max().item()) < 1e-6
    assert float((s_raw - s_sc).abs().max().item()) < 1e-6

    pos_ext = torch.tensor([0.0, 32768.0, 131072.0, 1_000_000.0])
    c_e, s_e = slow_clamp_rope_cos_sin(inv_f, pos_ext, native_max_pos=L_nat, phi_max=1.25)
    slow_mask = (inv_f * float(L_nat)) < (3.141592653589793 * 0.5)
    assert bool(slow_mask.any())
    # cos(phi_q - phi_k) = cos_q*cos_k + sin_q*sin_k must remain strictly > +0.30 even from pos 0 to 1,000,000!
    cos_lag_1m = c_e[3, :64] * c_e[0, :64] + s_e[3, :64] * s_e[0, :64]
    assert float(cos_lag_1m[slow_mask].min().item()) > 0.30

    # 2. O(k) zero-sort halo deduplication matches torch.sort reference bit-for-bit across adjacent/boundary/adaptive masks!
    torch.manual_seed(90)
    cfg_h = FoldKVConfig(block_size=16, sink_tokens=4, window_size=16, k_unfold=4, cold_bits=3, rebase_positions=True)
    cache_h = FoldKVCache(num_layers=1, head_dim=16, config=cfg_h)
    ly_h = cache_h.get_layer(0)
    ly_h.append_tokens(torch.randn(2, 2, 180, 16), torch.randn(2, 2, 180, 16))  # 10 archived blocks (0..9)
    # Include boundary blocks (0, 9), adjacent runs (0,1,2 and 5,6), and valid-prefix masked tails!
    tb = torch.tensor([
        [[[0, 1, 2, 5, 6, 9], [0, 3, 5, 6, 8, 9]], [[1, 2, 4, 7, 8, 9], [0, 1, 8, 9, 0, 0]]],
        [[[0, 2, 4, 6, 8, 9], [2, 3, 4, 5, 6, 7]], [[0, 1, 2, 3, 4, 5], [3, 6, 9, 0, 0, 0]]],
    ], dtype=torch.long)  # [2, 2, 2, 6]
    bv = torch.ones_like(tb, dtype=torch.bool)
    bv[0, 1, 1, 4:] = False
    bv[1, 1, 1, 3:] = False

    for halo in (1, 4, 8):
        b_ref, ib_ref, k_ref = ly_h.build_token_gather_indices(tb, halo=halo, blk_valid=bv, blocks_sorted=False)
        b_fast, ib_fast, k_fast = ly_h.build_token_gather_indices(tb, halo=halo, blk_valid=bv, blocks_sorted=True)
        for bi in range(2):
            for hi in range(2):
                for qi in range(2):
                    pos_ref = b_ref[bi, hi, qi][k_ref[bi, hi, qi]] * 16 + ib_ref[bi, hi, qi][k_ref[bi, hi, qi]]
                    pos_fast = b_fast[bi, hi, qi][k_fast[bi, hi, qi]] * 16 + ib_fast[bi, hi, qi][k_fast[bi, hi, qi]]
                    assert torch.equal(pos_ref, pos_fast), f"Zero-sort mismatch at halo={halo} ({bi},{hi},{qi})"
                    assert (pos_fast[1:] > pos_fast[:-1]).all()

    # 3. Pre-allocated dense KV slab growth + crop + batch_select + slow_clamp + LivingCache resume
    torch.manual_seed(91)
    cfg_m = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist = torch.randint(1, 128, (1, 140))  # > 2x native max_position_embeddings=64!
    q_tok = torch.randint(1, 128, (1, 6))

    for dmode in ("slow_clamp", "rebased_fp16"):
        for bath in ("none", "schur_proj", "unit_centered"):
            fcfg = FoldKVConfig(
                block_size=8, sink_tokens=4, window_size=16, k_unfold=2,
                dense_first_layers=1, dense_rope_mode=dmode, dense_rebased_k=4,
                radar_mode="ir_centroid_clean", radar_center_bath=bath,
                keep_inactive_radars=False, seam_halo=4,
                adaptive_k_max=5, adaptive_k_temp=0.4, adaptive_k_calibrate="std",
                adaptive_k_prefill=False, rebase_positions=True, rebase_sync_heads=True,
                index_mode="ivf", ivf_clusters=3, ivf_nprobe=2,
            )
            with attach_fold_memory(model, fcfg) as c_live:
                with torch.inference_mode():
                    model(input_ids=hist, past_key_values=c_live, use_cache=True)
                if dmode == "slow_clamp":
                    assert c_live.get_layer(0).is_dense_override
                    assert c_live.fold_config.dense_native_max_pos == 64
                    assert c_live.get_layer(0)._dense_cap >= 140
                else:
                    assert not c_live.get_layer(0).is_dense_override
                    assert c_live.get_layer(0).cold_bits is None
                    assert c_live.get_layer(0).base_k_unfold == 4
                    assert c_live.get_layer(1).cold_bits == 3
                # Inactive lab radars skipped when keep_inactive_radars=False & rebase=True
                assert len(c_live.get_layer(1).radar_centroids_lab) == 0
                assert len(c_live.get_layer(1).radar_centroids_pre) > 0
                with tempfile.TemporaryDirectory() as td:
                    p, _ = LivingCache.save(c_live, f"{td}/v06.lcache")
                    c_rel = LivingCache.load(p, device="cpu", verify=True)
                with torch.inference_mode():
                    out_live = model(input_ids=q_tok[:, :1], past_key_values=c_live, use_cache=True).logits
            with attach_fold_memory(model, c_rel):
                with torch.inference_mode():
                    out_rel = model(input_ids=q_tok[:, :1], past_key_values=c_rel, use_cache=True).logits
            assert torch.isfinite(out_live).all()
            assert float((out_live - out_rel).abs().max().item()) < 1e-5

    # 4. bulk_prefill() + decode_lock_chart + prefill_k_unfold=0 + rebase_sync_heads + query-tail preservation
    fcfg_lock = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
        cold_bits=3, radar_mode="ir_centroid_clean", rebase_positions=True,
        rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=4,
    )
    with attach_fold_memory(model, fcfg_lock) as c_lock:
        with torch.inference_mode():
            with c_lock.bulk_prefill():
                model(input_ids=hist, past_key_values=c_lock, use_cache=True)
            # Explicit bulk_prefill skipped cold unfold -> last_unique_unfolded_tokens == 0
            assert c_lock.get_layer(0).last_unique_unfolded_tokens == 0.0
            # Standalone multi-token question prompt OUTSIDE bulk_prefill MUST unfold cold memory!
            model(input_ids=q_tok[:, :2], past_key_values=c_lock, use_cache=True)
            assert c_lock.get_layer(0).last_unique_unfolded_tokens > 0.0
            # Decode token 0 populates & locks chart; decode token 1 reuses identical locked chart
            model(input_ids=q_tok[:, 2:3], past_key_values=c_lock, use_cache=True)
            locked0 = c_lock.get_layer(0)._locked_top_blk
            assert locked0 is not None
            assert torch.equal(locked0[:, 0], locked0[:, 1])  # rebase_sync_heads identical across KV heads!
            rem0 = c_lock.get_layer(0)._locked_remaining
            model(input_ids=q_tok[:, 3:4], past_key_values=c_lock, use_cache=True)
            assert c_lock.get_layer(0)._locked_remaining == rem0 - 1
            # Multi-token prompt clears decode lock cleanly
            model(input_ids=q_tok[:, 4:6], past_key_values=c_lock, use_cache=True)
            assert c_lock.get_layer(0)._locked_top_blk is None

    # 4b. Single-call long prompt WITHOUT bulk_prefill preserves full cold unfold on the trailing W_cfg tail!
    with attach_fold_memory(model, fcfg_lock) as c_tail:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=c_tail, use_cache=True)
            assert c_tail.get_layer(0).last_unique_unfolded_tokens > 0.0

    # 5. R1 audit regressions:
    #    (a) LivingCache.save/load exact 0.0 resume mid-decode-lock (both raw dense & rebased_fp16 + unit_centered)
    #    (b) batch_select_indices & batch_repeat_interleave exact 0.0 mid-decode-lock; crop() clears lock
    #    (c) 1-token bulk_prefill chunk with prefill_k_unfold=1 NEVER locks or leaks into standalone 1-token query
    #    (d) memory_stats exposes hot_kv_allocated_bytes / hot_kv_allocated_mib
    for dmode in ("raw", "rebased_fp16"):
        fcfg_r1 = FoldKVConfig(
            block_size=8, sink_tokens=4, window_size=16, k_unfold=2,
            dense_first_layers=1, dense_rope_mode=dmode, dense_rebased_k=4,
            cold_bits=3, radar_mode="ir_centroid_clean", radar_center_bath="unit_centered",
            adaptive_k_max=5, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
            rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True, decode_lock_steps=6,
        )
        with attach_fold_memory(model, fcfg_r1) as c_live:
            with torch.inference_mode():
                model(input_ids=hist, past_key_values=c_live, use_cache=True)
                # Populate active decode lock with 1 decode token
                model(input_ids=q_tok[:, 0:1], past_key_values=c_live, use_cache=True)
                assert c_live.get_layer(1)._locked_top_blk is not None
                assert c_live.get_layer(1)._locked_remaining == 5
                ms = c_live.memory_stats()
                assert "hot_kv_allocated_bytes" in ms and ms["hot_kv_allocated_bytes"] > 0
                assert "hot_kv_allocated_mib" in ms and ms["hot_kv_allocated_mib"] > 0.0
                with tempfile.TemporaryDirectory() as td:
                    p, _ = LivingCache.save(c_live, f"{td}/locked_{dmode}.lcache")
                    c_rel = LivingCache.load(p, device="cpu", verify=True)
                    c_bsel = LivingCache.load(p, device="cpu", verify=True)
                    c_brep = LivingCache.load(p, device="cpu", verify=True)
                    c_crop = LivingCache.load(p, device="cpu", verify=True)
                # Exact 0.0 logits on next locked decode token after save/load
                out_live = model(input_ids=q_tok[:, 1:2], past_key_values=c_live, use_cache=True).logits
        with attach_fold_memory(model, c_rel):
            with torch.inference_mode():
                out_rel = model(input_ids=q_tok[:, 1:2], past_key_values=c_rel, use_cache=True).logits
        assert float((out_live - out_rel).abs().max().item()) == 0.0

        # Identity batch_select_indices preserves lock -> exact 0.0 logits drift
        c_bsel.batch_select_indices(torch.tensor([0], dtype=torch.long))
        with attach_fold_memory(model, c_bsel):
            with torch.inference_mode():
                out_bsel = model(input_ids=q_tok[:, 1:2], past_key_values=c_bsel, use_cache=True).logits
        assert float((out_live - out_bsel).abs().max().item()) == 0.0

        # batch_repeat_interleave(2) preserves lock across repeated rows -> exact 0.0 logits drift
        c_brep.batch_repeat_interleave(2)
        with attach_fold_memory(model, c_brep):
            with torch.inference_mode():
                out_brep = model(
                    input_ids=q_tok[:, 1:2].repeat(2, 1), past_key_values=c_brep, use_cache=True
                ).logits
        # 1 ULP GEMV-vs-GEMM tolerance across batch=1 vs batch=2, plus exact row equality
        assert float((out_live[0] - out_brep[0]).abs().max().item()) < 1e-6
        assert float((out_brep[0] - out_brep[1]).abs().max().item()) == 0.0

        # Truncating crop() clears active lock explicitly (rollback semantics)
        c_crop.crop(c_crop.get_seq_length() - 1)
        assert c_crop.get_layer(1)._locked_top_blk is None

    # (c) Single-token final bulk chunk with prefill_k_unfold=1 must NOT lock or leak into standalone 1-token query!
    fcfg_bulk1 = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=1,
        cold_bits=3, radar_mode="ir_centroid_clean",
        adaptive_k_max=5, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
        rebase_positions=True, decode_lock_chart=True, decode_lock_steps=6,
    )
    fcfg_bulk1_nolock = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=1,
        cold_bits=3, radar_mode="ir_centroid_clean",
        adaptive_k_max=5, adaptive_k_temp=0.4, adaptive_k_calibrate="std", adaptive_k_prefill=False,
        rebase_positions=True, decode_lock_chart=False,
    )
    with attach_fold_memory(model, fcfg_bulk1) as c_b1:
        with torch.inference_mode():
            with c_b1.bulk_prefill():
                model(input_ids=hist[:, :-1], past_key_values=c_b1, use_cache=True)
                model(input_ids=hist[:, -1:], past_key_values=c_b1, use_cache=True)
            assert c_b1.get_layer(0)._locked_top_blk is None
            out_b1 = model(input_ids=q_tok[:, 0:1], past_key_values=c_b1, use_cache=True).logits
    with attach_fold_memory(model, fcfg_bulk1_nolock) as c_b1_ref:
        with torch.inference_mode():
            with c_b1_ref.bulk_prefill():
                model(input_ids=hist[:, :-1], past_key_values=c_b1_ref, use_cache=True)
                model(input_ids=hist[:, -1:], past_key_values=c_b1_ref, use_cache=True)
            out_b1_ref = model(input_ids=q_tok[:, 0:1], past_key_values=c_b1_ref, use_cache=True).logits
    assert float((out_b1 - out_b1_ref).abs().max().item()) == 0.0

    # (e) Diagnostic rank_summary records the FINAL subchunk of a boundary-split question prompt (not the first!)
    from gates.diag_beyond_native_131k import _run_prefill_and_eval

    class _TinyTok:
        eos_token_id = 0
        def decode(self, ids, skip_special_tokens=True):
            return "".join(str(int(i)) for i in ids)

    # hist_len=140 with S=4, W=16, B=8 -> 15 archived blocks (120 tok) + 16 window -> 4 tokens to next archive!
    # So a 12-token question splits into 8+4 across an archive boundary (n_b advances from 15 -> 16!).
    diag_item = {
        "idx": 0, "hist_ids": hist[0].tolist(), "q_ids": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "targets": ["0"], "max_new_tokens": 3,
    }
    diag_cfg = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, cold_bits=3,
        radar_mode="ir_centroid_clean", rebase_positions=True,
    )
    diag_res = _run_prefill_and_eval(
        model, _TinyTok(), diag_item, diag_cfg, device=torch.device("cpu"), prefill_chunk=32, record_target_ranks=[4],
    )
    # After 140 hist + first 8 of q_ids = 148 tokens (S=4 + 128 arch = 16 blocks + 16 win), final subchunk sees n_b=16!
    assert diag_res["rank_summary"]["per_layer"]["0"]["n_b_at_question_end"] == 16


def test_v07_subblock_radar_and_vectorized_bulk_prefill() -> None:
    """Verify v0.7 bit-exact batch archiving, sub-block radar (M=4) persistence/causality, and fast un-chopped bulk k=0 SDPA."""
    import tempfile
    from coherence_llm.memory import LivingCache
    from coherence_llm.memory.quant import PackedKIVIArena, pack_kivi_groupwise

    # 1. PackedKIVIArena.append_blocks_batch bit-exact parity vs sequential pack_kivi_groupwise + append
    torch.manual_seed(701)
    k_seq = torch.randn(2, 3, 8 * 16, 24)
    v_seq = torch.randn(2, 3, 8 * 16, 24)
    for nb in (3, 4, None):
        a_ref = PackedKIVIArena()
        for bi in range(8):
            a_ref.append(
                pack_kivi_groupwise(
                    k_seq[:, :, bi * 16 : (bi + 1) * 16, :],
                    v_seq[:, :, bi * 16 : (bi + 1) * 16, :],
                    n_bits=nb,
                    group_size=16,
                    offload_to_cpu=True,
                    bit_pack=True,
                )
            )
        a_bat = PackedKIVIArena()
        a_bat.append_blocks_batch(
            k_seq, v_seq, block_size=16, n_bits=nb, group_size=16, offload_to_cpu=True, bit_pack=True
        )
        assert len(a_ref) == len(a_bat) == 8
        for bi in range(8):
            br, bb = a_ref[bi], a_bat[bi]
            if nb is None:
                assert torch.equal(br.k_exact, bb.k_exact) and torch.equal(br.v_exact, bb.v_exact)
            else:
                assert torch.equal(br.k_codes, bb.k_codes) and torch.equal(br.v_codes, bb.v_codes)
                assert torch.equal(br.k_min, bb.k_min) and torch.equal(br.k_scale, bb.k_scale)
                assert torch.equal(br.v_min, bb.v_min) and torch.equal(br.v_scale, bb.v_scale)

    # 2. Sub-block radar (radar_subblocks=4) causal invariance, batch independence, LivingCache 0.0 resume, & accounting
    torch.manual_seed(702)
    cfg_m = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist_b2 = torch.randint(1, 128, (2, 100))
    q_b2 = torch.randint(1, 128, (2, 4))

    for rebase in (True, False):
        for bath in ("none", "schur_proj", "unit_centered"):
            fcfg = FoldKVConfig(
                block_size=8, sink_tokens=4, window_size=16, k_unfold=2,
                cold_bits=3, radar_mode="ir_centroid_clean", radar_center_bath=bath,
                radar_subblocks=4, keep_inactive_radars=False, seam_halo=4,
                adaptive_k_max=5, adaptive_k_temp=0.4, adaptive_k_calibrate="std",
                adaptive_k_prefill=True, rebase_positions=rebase, rebase_sync_heads=True,
                decode_lock_chart=True, decode_lock_steps=4,
            )
            # Batch-row independence check: row 0 inside batch=2 matches row 0 run solo
            with attach_fold_memory(model, fcfg) as c_b2:
                with torch.inference_mode():
                    model(input_ids=hist_b2, past_key_values=c_b2, use_cache=True)
                    out_b2 = model(input_ids=q_b2[:, :1], past_key_values=c_b2, use_cache=True).logits
                ly0 = c_b2.get_layer(0)
                n_b = ly0.num_archived_blocks
                active_sub = ly0.radar_sub_pre if rebase else ly0.radar_sub_lab
                assert len(active_sub) == n_b * 4
                mb = ly0.memory_bytes()
                assert mb["radar_occupied_bytes"] >= active_sub.occupied_bytes()
                assert mb["radar_bytes"] >= 2 * 2 * n_b * 4 * 4  # honestly accounts for M=4 sub-centroids
                # LivingCache 0.0 exact resume mid-lock with sub-block radar & sub bath sums!
                with tempfile.TemporaryDirectory() as td:
                    p, _ = LivingCache.save(c_b2, f"{td}/sub_{rebase}_{bath}.lcache")
                    c_rel = LivingCache.load(p, device="cpu", verify=True)
                    c_sel = LivingCache.load(p, device="cpu", verify=True)
                with torch.inference_mode():
                    out_next_live = model(input_ids=q_b2[:, 1:2], past_key_values=c_b2, use_cache=True).logits
            with attach_fold_memory(model, c_rel):
                with torch.inference_mode():
                    out_next_rel = model(input_ids=q_b2[:, 1:2], past_key_values=c_rel, use_cache=True).logits
            assert float((out_next_live - out_next_rel).abs().max().item()) == 0.0

            c_sel.batch_select_indices(torch.tensor([1, 0], dtype=torch.long))
            with attach_fold_memory(model, c_sel):
                with torch.inference_mode():
                    out_next_sel = model(input_ids=q_b2[[1, 0], 1:2], past_key_values=c_sel, use_cache=True).logits
            assert float((out_next_live[0] - out_next_sel[1]).abs().max().item()) == 0.0
            assert float((out_next_live[1] - out_next_sel[0]).abs().max().item()) == 0.0

            with attach_fold_memory(model, fcfg) as c_b1:
                with torch.inference_mode():
                    model(input_ids=hist_b2[:1], past_key_values=c_b1, use_cache=True)
                    out_b1 = model(input_ids=q_b2[:1, :1], past_key_values=c_b1, use_cache=True).logits
            assert float((out_b2[0] - out_b1[0]).abs().max().item()) < 1e-5

    # 3. Un-chopped fast bulk k=0 SDPA exact parity vs block-chopped k=0 (rebase=False) + causal/batch checks (rebase=True)
    hist_long = torch.randint(1, 128, (1, 108))
    q_one = torch.randint(1, 128, (1, 3))
    fcfg_lab_k0 = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
        cold_bits=3, radar_mode="ir_centroid_clean", radar_subblocks=4, rebase_positions=False,
    )
    # Chunk=8 (1x block_size -> chopped path) vs Chunk=32 (4x block_size -> un-chopped SDPA + batch archive!)
    with attach_fold_memory(model, fcfg_lab_k0) as c_ch8:
        with torch.inference_mode():
            with c_ch8.bulk_prefill():
                for i in range(0, hist_long.shape[1], 8):
                    model(input_ids=hist_long[:, i : i + 8], past_key_values=c_ch8, use_cache=True)
            out_ch8 = model(input_ids=q_one, past_key_values=c_ch8, use_cache=True).logits
    with attach_fold_memory(model, fcfg_lab_k0) as c_ch32:
        with torch.inference_mode():
            with c_ch32.bulk_prefill():
                for i in range(0, hist_long.shape[1], 32):
                    model(input_ids=hist_long[:, i : i + 32], past_key_values=c_ch32, use_cache=True)
            out_ch32 = model(input_ids=q_one, past_key_values=c_ch32, use_cache=True).logits
    assert float((out_ch8 - out_ch32).abs().max().item()) < 1e-4

    # Rebased un-chopped bulk k=0: EXACT chunk-size invariance across chunk=4 vs chunk=32 vs full-call (history + query!)
    fcfg_re_k0 = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
        cold_bits=3, radar_mode="ir_centroid_clean", radar_subblocks=4, radar_center_bath="unit_centered",
        rebase_positions=True, rebase_sync_heads=True, decode_lock_chart=True,
    )
    with attach_fold_memory(model, fcfg_re_k0) as c_re_c4:
        with torch.inference_mode():
            with c_re_c4.bulk_prefill():
                h_re_c4 = torch.cat(
                    [model(input_ids=hist_long[:, i : i + 4], past_key_values=c_re_c4, use_cache=True).logits for i in range(0, hist_long.shape[1], 4)],
                    dim=1,
                )
            q_re_c4 = model(input_ids=q_one, past_key_values=c_re_c4, use_cache=True).logits
    with attach_fold_memory(model, fcfg_re_k0) as c_re_fast:
        with torch.inference_mode():
            with c_re_fast.bulk_prefill():
                h_re_fast = model(input_ids=hist_long, past_key_values=c_re_fast, use_cache=True).logits
            assert c_re_fast.get_layer(0).last_unique_unfolded_tokens == 0.0
            assert len(c_re_fast.get_layer(0).radar_sub_pre) == c_re_fast.get_layer(0).num_archived_blocks * 4
            out_re_q = model(input_ids=q_one, past_key_values=c_re_fast, use_cache=True).logits
            assert c_re_fast.get_layer(0).last_unique_unfolded_tokens > 0.0
            assert torch.isfinite(out_re_q).all()
    assert float((h_re_c4 - h_re_fast).abs().max().item()) < 1e-5
    assert float((q_re_c4 - out_re_q).abs().max().item()) < 1e-5
    assert torch.equal(q_re_c4.argmax(dim=-1), out_re_q.argmax(dim=-1))


def test_v08_zscore_sync_centered_subblock_ivf_unchopped_bulk_unfold_and_full_stack() -> None:
    """Verify v0.8 z-score head fusion, centered sub-block IVF, un-chopped bulk unfold, and Path A full-stack composition."""
    import tempfile
    import pytest
    from coherence_llm import LivingCache, anatomy, heal, optimize
    from coherence_llm.memory.ivf import SphericalIVFIndex

    # 1. Config validation
    with pytest.raises(ValueError, match="rebase_sync_mode"):
        FoldKVConfig(rebase_sync_mode="invalid")
    with pytest.raises(ValueError, match="prefill_unfold_stride"):
        FoldKVConfig(prefill_unfold_stride=0)

    # 2. Z-score cross-head fusion invariance to head-norm scaling (prevents loud non-retrieval head drowning!)
    torch.manual_seed(801)
    cfg_z = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, cold_bits=3,
        radar_mode="ir_centroid_clean", radar_center_bath="unit_centered", radar_subblocks=4,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
    )
    c_z = FoldKVCache(num_layers=1, head_dim=16, config=cfg_z)
    ly_z = c_z.get_layer(0)
    ly_z.append_tokens(torch.randn(1, 2, 180, 16), torch.randn(1, 2, 180, 16))
    q_base = torch.randn(1, 4, 2, 16)
    q_scaled = q_base.clone()
    # Scale head group 0 (KV head 0) by 20x — raw max would be hijacked, zscore must stay IDENTICAL!
    q_scaled[:, :2, :, :] *= 20.0
    tb_base, _ = ly_z.select_blocks_adaptive(q_base, q_pre=q_base, scaling=0.25)
    tb_scaled, _ = ly_z.select_blocks_adaptive(q_scaled, q_pre=q_scaled, scaling=0.25)
    assert torch.equal(tb_base, tb_scaled), "zscore head fusion must be invariant to positive per-head query norm scaling!"
    assert torch.equal(tb_base[:, 0], tb_base[:, 1]), "rebase_sync_heads must produce synchronized charts across KV heads!"

    # 3. Centered sub-block SphericalIVFIndex: exact streaming vs full build parity + resident_bytes accounts for bath_mean
    torch.manual_seed(802)
    feats = torch.randn(2, 20 * 4, 12) + 3.0  # strong common anisotropy cone!
    ivf_full = SphericalIVFIndex.build(feats, num_clusters=4, n_iters=10, anchor_blocks=8, subblocks_per_block=4, center_bath=True)
    ivf_stream = SphericalIVFIndex.build(feats[:, : 12 * 4, :], num_clusters=4, n_iters=10, anchor_blocks=8, subblocks_per_block=4, center_bath=True)
    ivf_stream.extend_blocks(feats[:, 12 * 4 :, :])
    assert ivf_full.bath_mean is not None and ivf_stream.bath_mean is not None
    assert torch.equal(ivf_full.centroids, ivf_stream.centroids)
    assert torch.equal(ivf_full.assignments, ivf_stream.assignments)
    assert ivf_full.num_blocks == 20 and ivf_stream.num_blocks == 20
    q_ivf = torch.randn(2, 2, 3, 12)
    m_full, sc_full = ivf_full.probe(q_ivf, n_probe=2)
    m_stream, sc_stream = ivf_stream.probe(q_ivf, n_probe=2)
    assert m_full.shape == (2, 3, 20)
    assert torch.equal(m_full, m_stream) and sc_full == sc_stream
    base_bytes = ivf_full.centroids.numel() * 4 + ivf_full.assignments.numel() * 8
    assert ivf_full.resident_bytes() == base_bytes + ivf_full.bath_mean.numel() * 4

    # 4. Un-chopped fast_bulk_unfold (prefill_k_unfold > 0 inside bulk_prefill) + stride + causal prefix & batch independence!
    torch.manual_seed(803)
    cfg_m = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist_a = torch.randint(1, 128, (1, 128))
    hist_b = hist_a.clone()
    hist_b[:, 96:] = (hist_b[:, 96:] + 17) % 127 + 1  # mutate second half of second 64-tok chunk!
    q_one = torch.randint(1, 128, (1, 4))

    for rebase in (False, True):
        for halo in (0, 4):
            for stride in (1, 2):
                fcfg_u = FoldKVConfig(
                    block_size=8, sink_tokens=4, window_size=16, k_unfold=3,
                    prefill_k_unfold=2, prefill_unfold_stride=stride,
                    cold_bits=3, radar_mode="ir_centroid_clean", radar_center_bath="unit_centered",
                    radar_subblocks=4, seam_halo=halo, index_mode="ivf", ivf_clusters=4, ivf_nprobe=2,
                    rebase_positions=rebase, rebase_sync_heads=True, rebase_sync_mode="zscore",
                    decode_lock_chart=True,
                )
                with attach_fold_memory(model, fcfg_u) as ca:
                    with torch.inference_mode():
                        with ca.bulk_prefill():
                            la0 = model(input_ids=hist_a[:, :64], past_key_values=ca, use_cache=True).logits
                            la1 = model(input_ids=hist_a[:, 64:128], past_key_values=ca, use_cache=True).logits
                        qa = model(input_ids=q_one, past_key_values=ca, use_cache=True).logits
                with attach_fold_memory(model, fcfg_u) as cb:
                    with torch.inference_mode():
                        with cb.bulk_prefill():
                            lb0 = model(input_ids=hist_b[:, :64], past_key_values=cb, use_cache=True).logits
                            lb1 = model(input_ids=hist_b[:, 64:128], past_key_values=cb, use_cache=True).logits
                # Strict causal prefix independence: mutating tokens [96..128) MUST NOT affect logits [0..96)!
                assert float((la0 - lb0).abs().max().item()) == 0.0
                assert float((la1[:, :32, :] - lb1[:, :32, :]).abs().max().item()) < 1e-5
                assert torch.isfinite(qa).all()

    # Exact batch independence under zscore + centered sub-block IVF + un-chopped bulk unfold
    fcfg_bat = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=3, prefill_k_unfold=2,
        cold_bits=3, radar_mode="ir_centroid_clean", radar_center_bath="unit_centered",
        radar_subblocks=4, seam_halo=4, index_mode="ivf", ivf_clusters=4, ivf_nprobe=2,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
        adaptive_k_max=6, adaptive_k_calibrate="std", adaptive_k_prefill=False, decode_lock_chart=True,
    )
    hist_2 = torch.cat([hist_a, hist_b], dim=0)
    q_2 = torch.cat([q_one, q_one], dim=0)
    with attach_fold_memory(model, fcfg_bat) as c_b2:
        with torch.inference_mode():
            with c_b2.bulk_prefill():
                model(input_ids=hist_2[:, :64], past_key_values=c_b2, use_cache=True)
                model(input_ids=hist_2[:, 64:128], past_key_values=c_b2, use_cache=True)
            out_b2 = model(input_ids=q_2, past_key_values=c_b2, use_cache=True).logits
    with attach_fold_memory(model, fcfg_bat) as c_s0:
        with torch.inference_mode():
            with c_s0.bulk_prefill():
                model(input_ids=hist_a[:, :64], past_key_values=c_s0, use_cache=True)
                model(input_ids=hist_a[:, 64:128], past_key_values=c_s0, use_cache=True)
            out_s0 = model(input_ids=q_one, past_key_values=c_s0, use_cache=True).logits
    assert float((out_b2[0] - out_s0[0]).abs().max().item()) < 1e-5

    # 5. Path A Full-Stack Composition on Qwen3 (QK-Norm): Anatomy -> GQA Compact -> SplitUV -> TuningFork -> v0.8 FoldKV -> LivingCache 0.0!
    cal = torch.randint(1, 128, (8, 32))
    anat = anatomy.scan(model, cal, block_size=8, batch_size=2)
    prist = heal.capture_pristine_targets(model, cal, targets=("o_proj",), batch_size=2)
    comp = optimize.fold_kv_groups_mean_bias(model, anat, groups_per_layer=1, layers=[1, 2], compact=True)
    assert comp.layers_compacted == [1, 2]
    uv = optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=8)
    assert uv.modules_replaced > 0
    tf = heal.heal_closed_form_tuning_fork(model, cal, prist, batch_size=2)
    assert tf.mean_o_proj_err_after <= tf.mean_o_proj_err_before

    with attach_fold_memory(model, fcfg_bat) as c_fs:
        with torch.inference_mode():
            with c_fs.bulk_prefill():
                model(input_ids=hist_a[:, :64], past_key_values=c_fs, use_cache=True)
                model(input_ids=hist_a[:, 64:128], past_key_values=c_fs, use_cache=True)
            with tempfile.TemporaryDirectory() as td:
                p_fs, _ = LivingCache.save(c_fs, f"{td}/fs_v08.lcache")
                c_fs_rel = LivingCache.load(p_fs, device="cpu", verify=True)
            out_fs_live = model(input_ids=q_one, past_key_values=c_fs, use_cache=True).logits
    with attach_fold_memory(model, c_fs_rel):
        with torch.inference_mode():
            out_fs_rel = model(input_ids=q_one, past_key_values=c_fs_rel, use_cache=True).logits
    assert float((out_fs_live - out_fs_rel).abs().max().item()) == 0.0

    # 6. Astra R1 P1-1 regression: EXACT chunk-size invariance on un-chopped bulk unfold!
    # (a) Exact float32 precision (<1e-5) with lossless cold_bits=16 across all 8 combos (rebase x halo x stride)
    #     plus (b) 1,536-token chunk=32 vs chunk=256 with production cold_bits=3 (unit_centered + none, stride 1 & 4).
    torch.manual_seed(804)
    model_ci = Qwen3ForCausalLM(cfg_m).eval()
    hist_ci = torch.randint(1, 128, (1, 192))
    q_ci = torch.randint(1, 128, (1, 8))
    for rebase in (False, True):
        for halo in (0, 4):
            for stride in (1, 2):
                fcfg_ci = FoldKVConfig(
                    block_size=8, sink_tokens=4, window_size=16, k_unfold=3,
                    prefill_k_unfold=2, prefill_unfold_stride=stride,
                    cold_bits=16, radar_mode="depth_adaptive_ir", radar_center_bath="none",
                    radar_subblocks=4, seam_halo=halo, index_mode="flat",
                    rebase_positions=rebase, rebase_sync_heads=True, rebase_sync_mode="zscore",
                )
                with attach_fold_memory(model_ci, fcfg_ci) as c_sm:
                    with torch.inference_mode():
                        with c_sm.bulk_prefill():
                            h_sm = torch.cat(
                                [model_ci(input_ids=hist_ci[:, i : i + 8], past_key_values=c_sm, use_cache=True).logits for i in range(0, hist_ci.shape[1], 8)],
                                dim=1,
                            )
                        q_sm = model_ci(input_ids=q_ci, past_key_values=c_sm, use_cache=True).logits
                with attach_fold_memory(model_ci, fcfg_ci) as c_lg:
                    with torch.inference_mode():
                        with c_lg.bulk_prefill():
                            h_lg = torch.cat(
                                [model_ci(input_ids=hist_ci[:, i : i + 64], past_key_values=c_lg, use_cache=True).logits for i in range(0, hist_ci.shape[1], 64)],
                                dim=1,
                            )
                        q_lg = model_ci(input_ids=q_ci, past_key_values=c_lg, use_cache=True).logits
                assert float((h_sm - h_lg).abs().max().item()) < 1e-5, f"History chunk drift (rebase={rebase}, halo={halo}, stride={stride})"
                assert float((q_sm - q_lg).abs().max().item()) < 1e-5, f"Query chunk drift (rebase={rebase}, halo={halo}, stride={stride})"

    # Production 3-bit KIVI 1,536-tok chunk=32 vs 256 (unit_centered chopped & none un-chopped, stride=1 & 4)
    hist_big = torch.randint(1, 128, (1, 1536))
    for center in ("none", "unit_centered"):
        for stride in (1, 4):
            fcfg_big = FoldKVConfig(
                block_size=32, sink_tokens=4, window_size=256, k_unfold=4,
                prefill_k_unfold=4, prefill_unfold_stride=stride,
                cold_bits=3, radar_mode="depth_adaptive_ir", radar_center_bath=center,
                radar_subblocks=4, seam_halo=8, index_mode="flat",
                rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
            )
            with attach_fold_memory(model_ci, fcfg_big) as c32:
                with torch.inference_mode():
                    with c32.bulk_prefill():
                        h32 = torch.cat(
                            [model_ci(input_ids=hist_big[:, i : i + 32], past_key_values=c32, use_cache=True).logits for i in range(0, hist_big.shape[1], 32)],
                            dim=1,
                        )
                    q32 = model_ci(input_ids=q_ci, past_key_values=c32, use_cache=True).logits
            with attach_fold_memory(model_ci, fcfg_big) as c256:
                with torch.inference_mode():
                    with c256.bulk_prefill():
                        h256 = torch.cat(
                            [model_ci(input_ids=hist_big[:, i : i + 256], past_key_values=c256, use_cache=True).logits for i in range(0, hist_big.shape[1], 256)],
                            dim=1,
                        )
                    q256 = model_ci(input_ids=q_ci, past_key_values=c256, use_cache=True).logits
            assert int((h32.argmax(-1) != h256.argmax(-1)).sum().item()) == 0
            assert int((q32.argmax(-1) != q256.argmax(-1)).sum().item()) == 0
            assert float((q32 - q256).abs().max().item()) < 5e-4

    # 7. Astra R1 P1-2 regression: diag_beyond_native_131k rank_diag matches ACTUAL post-IVF selection 100%!
    from gates.diag_beyond_native_131k import _run_prefill_and_eval

    class _DummyTok:
        eos_token_id = None
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids)

    torch.manual_seed(805)
    hist_ivf = torch.randint(1, 128, (1, 1024))[0].tolist()
    q_ivf_ids = torch.randint(1, 128, (1, 8))[0].tolist()
    fcfg_diag_ivf = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=16, prefill_k_unfold=0,
        cold_bits=3, radar_mode="ir_centroid_clean", radar_center_bath="unit_centered",
        radar_subblocks=4, index_mode="ivf", ivf_clusters=8, ivf_nprobe=1,
        rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
    )
    res_ivf = _run_prefill_and_eval(
        model_ci,
        _DummyTok(),
        {"hist_ids": hist_ivf, "q_ids": q_ivf_ids, "targets": ["1"], "max_new_tokens": 2},
        fcfg_diag_ivf,
        task_name="niah_single",
        device=torch.device("cpu"),
        prefill_chunk=64,
        record_target_ranks=[10],
    )
    for li_s, info in res_ivf["rank_summary"]["per_layer"].items():
        actual_hits = int(info["hit_heads_of_nkv"].split("/")[0])
        assert info["top16_heads"] == actual_hits, (
            f"Layer {li_s} post-IVF top16_heads={info['top16_heads']} disagreed with actual hits={actual_hits}!"
        )


def test_v09_hadamard_lm_cold_kv_and_clr_tq4_unified_stack() -> None:
    """Verify v0.9 Hadamard-Rotated Lloyd-Max cold KV (2/3-bit) & CLR TQ4 weight quantization end-to-end."""
    import tempfile
    import pytest
    from coherence_llm import LivingCache, anatomy, heal, optimize
    from coherence_llm.memory.quant import (
        PackedKIVIArena,
        pack_kivi_groupwise,
        unpack_kivi_groupwise,
        walsh_hadamard_transform,
    )
    from coherence_llm.optimize.tq_quant import (
        quantize_model_clr_tq,
        quantize_model_stock_uniform_w4,
        quantize_tensor_group_uniform,
        quantize_tensor_rht_lloyd_max,
    )

    # 1. Config validation
    with pytest.raises(ValueError, match="cold_codec"):
        FoldKVConfig(cold_codec="invalid")
    with pytest.raises(ValueError, match="hadamard_lm"):
        FoldKVConfig(cold_codec="hadamard_lm", cold_bits=5)

    # 2. Walsh-Hadamard orthogonality & bit-exact single-vs-batch + arena unpack parity across 2/3/4-bit
    torch.manual_seed(901)
    x = torch.randn(2, 4, 32)
    hx = walsh_hadamard_transform(x)
    assert float((walsh_hadamard_transform(hx) - x).abs().max().item()) < 1e-5
    assert float((hx.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()) < 1e-5

    k_all = torch.randn(1, 2, 64, 16)
    v_all = torch.randn(1, 2, 64, 16)
    k_all[..., 3] *= 10.0
    v_all[..., 5] *= 8.0
    for bits in (2, 3, 4):
        a_seq = PackedKIVIArena()
        for bi in range(4):
            blk = pack_kivi_groupwise(
                k_all[:, :, bi * 16 : (bi + 1) * 16, :],
                v_all[:, :, bi * 16 : (bi + 1) * 16, :],
                n_bits=bits,
                group_size=16,
                offload_to_cpu=False,
                bit_pack=True,
                codec="hadamard_lm",
                rotate_seed=1337,
            )
            assert blk.k_min is None and blk.v_min is None and blk.codec == "hadamard_lm"
            a_seq.append(blk)
        a_bat = PackedKIVIArena()
        a_bat.append_blocks_batch(
            k_all, v_all, block_size=16, n_bits=bits, group_size=16,
            offload_to_cpu=False, bit_pack=True, codec="hadamard_lm", rotate_seed=1337,
        )
        assert torch.equal(a_seq.k_codes[:4], a_bat.k_codes[:4])
        assert torch.equal(a_seq.v_codes[:4], a_bat.v_codes[:4])
        assert torch.equal(a_seq.k_scale[:4], a_bat.k_scale[:4])
        assert torch.equal(a_seq.v_scale[:4], a_bat.v_scale[:4])
        assert a_bat.k_min is None and a_bat.v_min is None

        # Unpack parity: unpack_kivi_groupwise vs PackedKIVIArena.unpack_unique
        ku_a, vu_a = a_bat.unpack_unique(torch.arange(4), device=torch.device("cpu"), dtype=torch.float32)
        for bi in range(4):
            kb, vb = unpack_kivi_groupwise(a_bat[bi], device="cpu", dtype=torch.float32)
            assert float((ku_a[:, :, bi] - kb).abs().max().item()) == 0.0
            assert float((vu_a[:, :, bi] - vb).abs().max().item()) == 0.0

    # Verify real byte reduction: 2-bit hadamard_lm strictly smaller than 3-bit KIVI (~1.5x+ smaller!)
    a_k3 = PackedKIVIArena()
    a_k3.append_blocks_batch(k_all, v_all, block_size=16, n_bits=3, group_size=16, offload_to_cpu=False, codec="kivi")
    a_h2 = PackedKIVIArena()
    a_h2.append_blocks_batch(k_all, v_all, block_size=16, n_bits=2, group_size=16, offload_to_cpu=False, codec="hadamard_lm")
    assert a_h2.occupied_tensor_bytes() < a_k3.occupied_tensor_bytes() * 0.72
    assert a_h2.theoretical_packed_bytes() < a_k3.theoretical_packed_bytes() * 0.72

    # 3. End-to-end FoldKVCache with mixed 2/3-bit hadamard_lm: LivingCache 0.0 drift, causal prefix, batch & chunk invariance!
    torch.manual_seed(902)
    cfg_m = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    )
    model = Qwen3ForCausalLM(cfg_m).eval()
    hist_a = torch.randint(1, 128, (1, 192))
    hist_b = hist_a.clone()
    hist_b[:, 128:] = (hist_b[:, 128:] + 13) % 127 + 1
    q_one = torch.randint(1, 128, (1, 4))

    fcfg_h = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=3, prefill_k_unfold=2,
        cold_bits=2, cold_bits_boundary=3, cold_codec="hadamard_lm", cold_rotate_seed=1337,
        radar_mode="ir_centroid_clean", radar_center_bath="none", radar_subblocks=4,
        seam_halo=4, rebase_positions=True, rebase_sync_heads=True, rebase_sync_mode="zscore",
        offload_cold_to_cpu=False,
    )
    with attach_fold_memory(model, fcfg_h) as c_a:
        # Verify mixed boundary 3-bit / interior 2-bit allocation across 6 layers
        assert [c_a.get_layer(i).cold_bits for i in range(6)] == [3, 3, 2, 2, 3, 3]
        with torch.inference_mode():
            with c_a.bulk_prefill():
                ha_sm = torch.cat(
                    [model(input_ids=hist_a[:, i : i + 8], past_key_values=c_a, use_cache=True).logits for i in range(0, 192, 8)],
                    dim=1,
                )
            with tempfile.TemporaryDirectory() as td:
                lp, _ = LivingCache.save(c_a, f"{td}/had2.lcache")
                c_rel = LivingCache.load(lp, device="cpu", verify=True)
            qa_live = model(input_ids=q_one, past_key_values=c_a, use_cache=True).logits
    with attach_fold_memory(model, c_rel):
        with torch.inference_mode():
            qa_rel = model(input_ids=q_one, past_key_values=c_rel, use_cache=True).logits
    assert float((qa_live - qa_rel).abs().max().item()) == 0.0

    # Chunk invariance (chunk=8 vs chunk=64) & causal prefix independence (hist_a vs hist_b)
    with attach_fold_memory(model, fcfg_h) as c_lg:
        with torch.inference_mode():
            with c_lg.bulk_prefill():
                ha_lg = torch.cat(
                    [model(input_ids=hist_a[:, i : i + 64], past_key_values=c_lg, use_cache=True).logits for i in range(0, 192, 64)],
                    dim=1,
                )
            qa_lg = model(input_ids=q_one, past_key_values=c_lg, use_cache=True).logits
    assert int((ha_sm.argmax(-1) != ha_lg.argmax(-1)).sum().item()) == 0
    assert int((qa_live.argmax(-1) != qa_lg.argmax(-1)).sum().item()) == 0

    with attach_fold_memory(model, fcfg_h) as c_b:
        with torch.inference_mode(), c_b.bulk_prefill():
            hb = torch.cat(
                [model(input_ids=hist_b[:, i : i + 64], past_key_values=c_b, use_cache=True).logits for i in range(0, 192, 64)],
                dim=1,
            )
    assert float((ha_lg[:, :128] - hb[:, :128]).abs().max().item()) == 0.0

    # 4. CLR TQ4 weight quantization beats uniform group-128 INT4 on outlier-heavy weights & composes full-stack!
    torch.manual_seed(903)
    w_out = torch.randn(64, 128)
    w_out[:, 7] *= 15.0
    wq_u, pb_u = quantize_tensor_group_uniform(w_out, n_bits=4, group_size=128)
    wq_r, pb_r = quantize_tensor_rht_lloyd_max(w_out, n_bits=4, block_size=64, seed=42)
    assert float((wq_r - w_out).norm().item()) < float((wq_u - w_out).norm().item()) * 0.65
    assert pb_u > 0 and pb_r > 0

    # P2-1 regression: unaligned RHT shape (128x96, block_size=64, W4) accounts for full padded rotated payload (8,704 B)
    _, pb_unaligned = quantize_tensor_rht_lloyd_max(torch.randn(128, 96), n_bits=4, block_size=64, seed=42)
    assert pb_unaligned == 8704

    # P1-3 regression: FP64 exact-input chunk invariance on seed=382 proves zero algorithmic chunk defect in hadamard_lm
    torch.manual_seed(382)
    m64 = Qwen3ForCausalLM(cfg_m).double().eval()
    h382 = torch.randint(1, 128, (1, 192))
    out64, snap64 = {}, {}
    for ch in (8, 64):
        with attach_fold_memory(m64, fcfg_h) as c64:
            with torch.inference_mode(), c64.bulk_prefill():
                out64[ch] = torch.cat(
                    [m64(input_ids=h382[:, i : i + ch], past_key_values=c64, use_cache=True).logits for i in range(0, 192, ch)],
                    dim=1,
                )
            snap64[ch] = [
                (
                    c64.get_layer(li).cold_blocks_pre.k_codes[: len(c64.get_layer(li).cold_blocks_pre)].clone(),
                    c64.get_layer(li).cold_blocks_pre.v_codes[: len(c64.get_layer(li).cold_blocks_pre)].clone(),
                    c64.get_layer(li).cold_blocks_pre.k_scale[: len(c64.get_layer(li).cold_blocks_pre)].clone(),
                    c64.get_layer(li).cold_blocks_pre.v_scale[: len(c64.get_layer(li).cold_blocks_pre)].clone(),
                )
                for li in range(6)
            ]
    assert int((out64[8].argmax(-1) != out64[64].argmax(-1)).sum().item()) == 0
    assert float((out64[8] - out64[64]).abs().max().item()) < 1e-6
    for li in range(6):
        for t8, t64 in zip(snap64[8][li], snap64[64][li]):
            assert torch.equal(t8, t64)

    # P2-3 regression: legacy v0.8 KIVI .lcache (no codec/rotate_seed fields -> defaults to 1337) resumes cleanly on Layer 1+
    fcfg_k3 = FoldKVConfig(
        block_size=8, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
        cold_bits=3, cold_codec="kivi", rebase_positions=True, offload_cold_to_cpu=False,
    )
    with attach_fold_memory(model, fcfg_k3) as c_leg:
        with torch.inference_mode(), c_leg.bulk_prefill():
            model(input_ids=hist_a[:, :64], past_key_values=c_leg, use_cache=True)
        with tempfile.TemporaryDirectory() as td:
            lp_leg, _ = LivingCache.save(c_leg, f"{td}/legacy_kivi.lcache")
            raw_pl = torch.load(lp_leg, map_location="cpu", weights_only=True)
            for ls in raw_pl["layers"]:
                for bk in ls["cold_blocks"] + ls["cold_blocks_pre"]:
                    bk.pop("codec", None)
                    bk.pop("rotate_seed", None)
            raw_pl["fold_config"].pop("cold_codec", None)
            raw_pl["fold_config"].pop("cold_rotate_seed", None)
            raw_pl["fold_config"].pop("cold_bits_boundary", None)
            lp_old = f"{td}/v08_stripped.lcache"
            torch.save(raw_pl, lp_old)
            c_old = LivingCache.load(lp_old, device="cpu", verify=False)
    with attach_fold_memory(model, c_old):
        with torch.inference_mode(), c_old.bulk_prefill():
            out_old = model(input_ids=hist_a[:, 64:128], past_key_values=c_old, use_cache=True).logits
    assert torch.isfinite(out_old).all() and len(c_old.get_layer(1).cold_blocks_pre) > 6

    # Full unified composition on Qwen3: exact 0-byte Stock vs Matched TQ4 + exact 0-byte Arm 3 vs Arm 4 healing!
    cal = torch.randint(1, 128, (8, 32))
    anat = anatomy.scan(model, cal, block_size=8, batch_size=2)
    prist = heal.capture_pristine_targets(model, cal, targets=("o_proj",), batch_size=2)
    model_stock = Qwen3ForCausalLM(cfg_m).eval()
    model_stock.load_state_dict(model.state_dict())
    rep_stock = quantize_model_stock_uniform_w4(model_stock, n_bits=4, group_size=64)
    model_matched = Qwen3ForCausalLM(cfg_m).eval()
    model_matched.load_state_dict(model.state_dict())
    rep_matched = quantize_model_clr_tq(
        model_matched, anat, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4,
        bits_boundary=4, boundary_first=0, boundary_last=0, block_size=64, dual_scale=False, seed=42,
    )
    assert rep_stock.packed_linear_bytes == rep_matched.packed_linear_bytes
    assert rep_stock.avg_linear_bits_effective == rep_matched.avg_linear_bits_effective
    assert rep_stock.linear_compression_ratio > 3.0 and rep_stock.modules_quantized > 0

    optimize.fold_kv_groups_mean_bias(model, anat, groups_per_layer=1, layers=[2, 3], compact=True)
    optimize.apply_split_uv_factoring(model, cut_ratio=0.25, block_size=8)
    rep_clr = quantize_model_clr_tq(
        model, anat, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6, bits_boundary=8,
        bits_low_kick=3, low_kick_frac=0.5, boundary_first=1, boundary_last=1, block_size=32, seed=42,
    )
    assert rep_clr.linear_compression_ratio > 2.2 and rep_clr.modules_quantized > 0
    tf = heal.heal_closed_form_tuning_fork(model, cal, prist, batch_size=2)
    assert tf.mean_o_proj_err_after <= tf.mean_o_proj_err_before

    with attach_fold_memory(model, fcfg_h) as c_u:
        with torch.inference_mode():
            with c_u.bulk_prefill():
                model(input_ids=hist_a[:, :64], past_key_values=c_u, use_cache=True)
            out_u = model(input_ids=q_one, past_key_values=c_u, use_cache=True).logits
    assert torch.isfinite(out_u).all()





