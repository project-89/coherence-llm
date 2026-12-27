"""Tests for DeepSeek MLA absorbed-latent virtual memory (MLAFoldLayer) and LivingCache SHA-256 persistence."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from coherence_llm.memory import (
    FoldKVConfig,
    LivingCache,
    MLAFoldConfig,
    MLAFoldLayer,
    apply_rope,
    attach_fold_memory,
    rope_cos_sin,
)
from coherence_llm.portable import PortableVault


def test_mla_absorbed_exact_parity_against_expanded_dense_attention() -> None:
    """Lossless MLAFoldLayer (cold_bits=None, k_unfold=all) must match dense expanded MLA attention to <1e-4."""
    torch.manual_seed(21)
    B, n_h, L = 1, 4, 28
    kv_lora, d_nope, d_pe, d_v = 16, 12, 8, 12
    scaling = 1.0 / math.sqrt(d_nope + d_pe)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_pe, 2, dtype=torch.float32) / d_pe))
    pos = torch.arange(0, L, dtype=torch.float32)
    cos, sin = rope_cos_sin(inv_freq, pos)  # [L, d_pe]

    c_kv = torch.randn(B, L, kv_lora)
    k_pe_pre = torch.randn(B, L, d_pe)
    k_pe_lab = apply_rope(k_pe_pre.unsqueeze(1), cos.view(1, 1, L, d_pe), sin.view(1, 1, L, d_pe)).squeeze(1)

    q_nope = torch.randn(B, n_h, L, d_nope)
    q_pe_pre = torch.randn(B, n_h, L, d_pe)
    q_pe_lab = apply_rope(q_pe_pre, cos.view(1, 1, L, d_pe), sin.view(1, 1, L, d_pe))

    W_uk = torch.randn(n_h, d_nope, kv_lora) * 0.2
    W_uv = torch.randn(n_h, d_v, kv_lora) * 0.2

    # Reference: explicitly expand K_nope and V per head, run full causal attention on the last token
    k_nope_exp = torch.einsum("blc,hdc->bhld", c_kv, W_uk)         # [B, n_h, L, d_nope]
    v_exp = torch.einsum("blc,hvc->bhlv", c_kv, W_uv)              # [B, n_h, L, d_v]
    k_pe_exp = k_pe_lab.unsqueeze(1).expand(B, n_h, L, d_pe)
    k_full = torch.cat([k_nope_exp, k_pe_exp], dim=-1)             # [B, n_h, L, d_nope + d_pe]
    q_last = torch.cat([q_nope[:, :, -1:, :], q_pe_lab[:, :, -1:, :]], dim=-1)
    scores_ref = torch.matmul(q_last, k_full.transpose(-2, -1)) * scaling
    out_ref = torch.matmul(F.softmax(scores_ref, dim=-1), v_exp)   # [B, n_h, 1, d_v]

    # MLAFoldLayer with block_size=4, sink=2, window=8 -> archives multiple cold blocks!
    mla = MLAFoldLayer(
        layer_idx=0,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=d_pe,
        inv_freq=inv_freq,
        config=MLAFoldConfig(block_size=4, sink_tokens=2, window_size=8, k_unfold=99, cold_bits=None),
    )
    # Stream in chunks to exercise archiving across steps
    for s0 in range(0, L, 7):
        s1 = min(L, s0 + 7)
        mla.append_latents(c_kv[:, s0:s1], k_pe_lab[:, s0:s1], k_pe_pre[:, s0:s1], positions=pos[s0:s1])

    assert mla.num_archived_blocks >= 4
    out_mla = mla.absorbed_attention(
        q_nope[:, :, -1:, :],
        q_pe_lab[:, :, -1:, :],
        W_uk,
        W_uv,
        scaling=scaling,
    )
    max_diff = float((out_mla - out_ref).abs().max().item())
    assert max_diff < 1e-4, f"Absorbed MLA parity error {max_diff} >= 1e-4"


def test_mla_3bit_cold_clean_radar_and_vault_export(tmp_path: Path) -> None:
    """3-bit KIVI MLA cold archive enforces zero UV leak on centroids and exports directly to PortableVault."""
    torch.manual_seed(22)
    kv_lora, d_pe = 16, 16
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_pe, 2, dtype=torch.float32) / d_pe))
    mla = MLAFoldLayer(
        layer_idx=0,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=d_pe,
        inv_freq=inv_freq,
        config=MLAFoldConfig(block_size=8, sink_tokens=2, window_size=8, k_unfold=2, cold_bits=3),
    )
    # Confirm some RoPE dims are UV (masked out) while all kv_lora dims are IR
    assert mla.ir_mask[:kv_lora].all()
    assert (~mla.ir_mask[kv_lora:]).any()

    L = 34
    pos = torch.arange(0, L, dtype=torch.float32)
    cos, sin = rope_cos_sin(inv_freq, pos)
    c_kv = torch.randn(1, L, kv_lora)
    k_pe_pre = torch.randn(1, L, d_pe)
    k_pe_lab = apply_rope(k_pe_pre.unsqueeze(1), cos.view(1, 1, L, d_pe), sin.view(1, 1, L, d_pe)).squeeze(1)
    mla.append_latents(c_kv, k_pe_lab, k_pe_pre, positions=pos)

    assert mla.num_archived_blocks == 3
    uv_mask = ~mla.ir_mask
    for c_lab, c_pre in zip(mla.radar_centroids_lab, mla.radar_centroids_pre):
        assert float(c_lab[..., uv_mask].abs().max().item()) == 0.0
        assert float(c_pre[..., uv_mask].abs().max().item()) == 0.0

    # Export archived latents directly into a fail-closed PortableVault
    latents = mla.export_archived_latents()
    assert latents.shape == (24, kv_lora)
    vault = PortableVault.from_latents({0: latents.numpy()}, metadata={"source": "mla_layer0"})
    vpath = vault.save(tmp_path / "mla.vault")
    reloaded = PortableVault.load(vpath)
    assert reloaded.layer_arrays[0].shape == (24, kv_lora)


def test_living_cache_exact_resume_and_tamper_rejection(tmp_path: Path) -> None:
    """LivingCache persists full FoldKVCache (including 3-bit cold archive) for bit-exact resume & rejects tampering."""
    torch.manual_seed(23)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prompt = torch.randint(0, 96, (1, 30))
    next_tok = torch.randint(0, 96, (1, 1))

    fcfg = FoldKVConfig(block_size=4, sink_tokens=2, window_size=8, k_unfold=2, cold_bits=3)

    # Session 1: prefill prompt -> cold blocks archived -> save LivingCache
    with attach_fold_memory(model, config=fcfg) as cache:
        with torch.inference_mode():
            model(input_ids=prompt, past_key_values=cache, use_cache=True)
        assert cache.get_layer(0).num_archived_blocks >= 4
        saved_path, digest = LivingCache.save(cache, tmp_path / "session1.lcache", metadata={"tag": "test"})
        assert len(digest) == 64

        # Reference continuation in Session 1
        with torch.inference_mode():
            logits_sess1 = model(input_ids=next_tok, past_key_values=cache, use_cache=True).logits

    # Session 2: reload cache from disk (zero re-prefill!) and run the exact same next token
    reloaded = LivingCache.load(saved_path)
    assert reloaded.get_seq_length() == 30
    assert reloaded.get_layer(0).num_archived_blocks >= 4

    with attach_fold_memory(model, cache=reloaded):
        with torch.inference_mode():
            logits_sess2 = model(input_ids=next_tok, past_key_values=reloaded, use_cache=True).logits

    diff = float((logits_sess1 - logits_sess2).abs().max().item())
    assert diff < 1e-5, f"LivingCache resumed logits differed by {diff}"

    # Fail-closed tamper rejection: flip one byte in the persisted blob
    raw = bytearray(saved_path.read_bytes())
    raw[-1] ^= 0xFF
    saved_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        LivingCache.load(saved_path, verify=True)


def test_living_cache_rebased_depth_adaptive_roundtrip_parity(tmp_path: Path) -> None:
    """P1.6a regression: LivingCache persists pre-RoPE IR envelopes for bit-exact rebased routing after reload."""
    torch.manual_seed(29)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prompt = torch.randint(0, 96, (1, 80))
    next_tok = torch.randint(0, 96, (1, 3))

    fcfg = FoldKVConfig(
        block_size=4,
        sink_tokens=2,
        window_size=12,
        k_unfold=3,
        cold_bits=3,
        radar_mode="depth_adaptive_ir",
        seam_halo=2,
        rebase_positions=True,
    )
    with attach_fold_memory(model, config=fcfg) as cache:
        with torch.inference_mode():
            model(input_ids=prompt, past_key_values=cache, use_cache=True)
        l0_before = cache.get_layer(0)
        assert l0_before.use_ir_envelope is True
        n_env_saved = len(l0_before.radar_box_min_pre)
        assert n_env_saved == l0_before.num_archived_blocks > 0
        saved_path, _ = LivingCache.save(cache, tmp_path / "rebased_adaptive.lcache")
        with torch.inference_mode():
            logits_sess1 = model(input_ids=next_tok, past_key_values=cache, use_cache=True).logits

    reloaded = LivingCache.load(saved_path)
    l0_after = reloaded.get_layer(0)
    assert l0_after.use_ir_envelope is True
    assert len(l0_after.radar_box_min_pre) == n_env_saved
    assert len(l0_after.radar_box_max_pre) == n_env_saved

    with attach_fold_memory(model, cache=reloaded):
        with torch.inference_mode():
            logits_sess2 = model(input_ids=next_tok, past_key_values=reloaded, use_cache=True).logits

    diff = float((logits_sess1 - logits_sess2).abs().max().item())
    assert diff < 1e-5, f"Rebased depth_adaptive_ir LivingCache resume differed by {diff}"


def test_living_cache_legacy_unpacked_migration_and_asymmetric_v_dim(tmp_path: Path) -> None:
    """P1-05 & P1-06 regressions: legacy bit_packed=False checkpoints migrate cleanly & survive new evictions."""
    import hashlib
    import io
    import json
    from coherence_llm.memory.living_cache import _dict_to_pack_kivi, _pack_kivi_to_dict
    from coherence_llm.memory.quant import bitunpack_last_dim, pack_kivi_groupwise, unpack_kivi_groupwise

    # 1. Asymmetric v_head_dim round-trip through LivingCache block serializer
    torch.manual_seed(55)
    k_a = torch.randn(1, 2, 16, 32)
    v_a = torch.randn(1, 2, 16, 12)
    blk_a = pack_kivi_groupwise(k_a, v_a, n_bits=3, group_size=16, offload_to_cpu=True, bit_pack=True)
    blk_a_rt = _dict_to_pack_kivi(_pack_kivi_to_dict(blk_a))
    assert blk_a_rt.resolved_head_dim() == 32 and blk_a_rt.resolved_v_head_dim() == 12
    rk0, rv0 = unpack_kivi_groupwise(blk_a, device="cpu", dtype=torch.float32)
    rk1, rv1 = unpack_kivi_groupwise(blk_a_rt, device="cpu", dtype=torch.float32)
    assert torch.equal(rk0, rk1) and torch.equal(rv0, rv1)

    # 2. Simulate genuine legacy 6f3b813 checkpoint (bit_packed=False, no bit_packed/head_dim/v_head_dim keys)
    torch.manual_seed(61)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    hist = torch.randint(0, 96, (1, 76))
    cont = torch.randint(0, 96, (1, 24))  # Triggers 3 MORE evictions after reload!
    fcfg = FoldKVConfig(block_size=8, sink_tokens=4, window_size=16, k_unfold=3, cold_bits=3, rebase_positions=True)

    with attach_fold_memory(model, config=fcfg) as cache:
        with torch.inference_mode():
            model(input_ids=hist, past_key_values=cache, use_cache=True)
        saved_path, _ = LivingCache.save(cache, tmp_path / "modern.lcache")
        with torch.inference_mode():
            ref_logits = model(input_ids=cont, past_key_values=cache, use_cache=True).logits

    # Rewrite payload into exact legacy 6f3b813 byte-per-code format (unpacked uint8 codes, no new keys)
    payload = torch.load(io.BytesIO(saved_path.read_bytes()), map_location="cpu", weights_only=True)
    for ls in payload["layers"]:
        for key in ("cold_blocks", "cold_blocks_pre"):
            for bd in ls[key]:
                if bd["n_bits"] in (1, 2, 3, 4) and bd.get("bit_packed", False):
                    dh = int(bd["head_dim"])
                    dv = int(bd.get("v_head_dim", dh))
                    bd["k_codes"] = bitunpack_last_dim(bd["k_codes"], int(bd["n_bits"]), dh)
                    bd["v_codes"] = bitunpack_last_dim(bd["v_codes"], int(bd["n_bits"]), dv)
                bd.pop("bit_packed", None)
                bd.pop("head_dim", None)
                bd.pop("v_head_dim", None)
    legacy_path = tmp_path / "legacy_6f3b813.lcache"
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw = buf.getvalue()
    legacy_path.write_bytes(raw)
    legacy_path.with_suffix(".lcache.sha256.json").write_text(
        json.dumps({"schema": "coherence-living-cache-v1", "file": legacy_path.name, "sha256": hashlib.sha256(raw).hexdigest()})
    )

    reloaded = LivingCache.load(legacy_path, device="cpu", verify=True)
    assert reloaded.get_layer(0).cold_blocks_pre.bit_packed is True
    n_before = reloaded.get_layer(0).num_archived_blocks
    with attach_fold_memory(model, cache=reloaded):
        with torch.inference_mode():
            got_logits = model(input_ids=cont, past_key_values=reloaded, use_cache=True).logits
    assert reloaded.get_layer(0).num_archived_blocks == n_before + 3
    assert float((ref_logits - got_logits).abs().max().item()) < 1e-5
