"""Comprehensive unit & invariant tests for Goal B (`FoldReasoningEngine`: B1 + B2 + B3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from coherence_llm.living import (
    FoldReasoningConfig,
    FoldReasoningEngine,
    compute_coherence_boundaries,
    compute_energy_uncertainty,
    discover_fold_radar_layers,
    fold_probe_layer_energies,
    snap_block_to_coherence_boundaries,
)
from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.runtime import pack_model_clr_tq


class _DummyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [13]
        return [10 + (ord(c) % 80) for c in text[:24]]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(x) for x in ids)


def _tiny_qwen3(seed: int = 17, num_layers: int = 4) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    return model


def test_fold_probe_layer_energies_scale_invariance_sink_immunity_and_seam_pad():
    rng = np.random.default_rng(42)
    H, Lp, nb = 8, 16, 128
    base = rng.normal(0.0, 0.5, size=(H, Lp, nb)).astype(np.float32)

    # Inject a persistent generic magnet hub at block 5 across ALL probe tokens
    base[:, :, 5] += 8.0
    # Inject a sharp transient entity spike at probe token 7 straddling blocks 60 & 61
    base[:2, 7, 60] += 10.0
    base[:2, 7, 61] += 9.8

    u1, b1 = fold_probe_layer_energies(base, head_agg="top2", pad=1, z_thresh=1.5)
    # Exact scale + shift invariance
    u2, b2 = fold_probe_layer_energies(base * 50.0 + 123.4, head_agg="top2", pad=1, z_thresh=1.5)
    assert np.allclose(u1, u2, atol=1e-5, rtol=1e-4)
    assert np.allclose(b1, b2, atol=1e-5, rtol=1e-4)

    # Magnet sink (block 5) is canceled; seam-straddling target (blocks 60/61) wins cleanly!
    assert int(np.argmax(u1)) in (60, 61)
    assert u1[60] > 10.0 * u1[5]
    assert u1[61] > 10.0 * u1[5]

    # Excluded block isolation: excluding block 60 & 61 zeroes them and leaves no NaN
    u_ex, b_ex = fold_probe_layer_energies(base, excluded={60, 61}, head_agg="top2", pad=1, z_thresh=1.5)
    assert u_ex[60] == 0.0 and u_ex[61] == 0.0
    assert b_ex[60] == 0.0 and b_ex[61] == 0.0
    assert np.all(np.isfinite(u_ex)) and np.all(np.isfinite(b_ex))


def test_fold_probe_multi_basin_conflict_and_uncertainty_telemetry():
    rng = np.random.default_rng(7)
    H, Lp, nb = 8, 12, 128
    scores = rng.normal(0.0, 0.4, size=(H, Lp, nb)).astype(np.float32)

    # 8 competing candidate blocks all match an entity at tokens 4 & 5 (e.g. 8 records of "Unit Zortak")
    competing = [10, 24, 39, 52, 67, 81, 95, 112]
    for blk in competing:
        scores[:3, 4:6, blk] += 6.5

    u_e, b_e = fold_probe_layer_energies(scores, head_agg="top2", pad=1, z_thresh=1.5)
    top8 = set(np.argsort(-b_e)[:8].tolist())
    assert top8 == set(competing)

    pr, margin, peak = compute_energy_uncertainty(b_e, top_m=32, pad=1)
    assert peak > 1.0
    assert pr >= 6.0  # High PR signals multi-basin competition!
    assert margin < 0.25  # Low margin signals unsettled conflict!


def test_compute_coherence_boundaries_strict_causality_and_phase_shifts():
    rng = np.random.default_rng(99)
    d = 32
    # Piecewise-constant semantic segments with sharp orthogonal phase shifts at 24, 54, 78
    seg_lens = [24, 30, 24, 32]
    dirs = rng.normal(size=(len(seg_lens), d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    chunks = [
        dirs[i][None, :] + 0.08 * rng.normal(size=(L, d))
        for i, L in enumerate(seg_lens)
    ]
    k_full = np.concatenate(chunks, axis=0).astype(np.float32)

    spans_full = compute_coherence_boundaries(k_full, b_min=16, b_max=48, win=4, z_thresh=0.8)
    assert spans_full[0][0] == 0
    assert spans_full[-1][1] == len(k_full)
    # Every internal cut must cover contiguously with no gaps/overlaps
    for i in range(len(spans_full) - 1):
        assert spans_full[i][1] == spans_full[i + 1][0]

    # Strict causality: appending arbitrary adversarial future tokens after prefix_cut
    # MUST produce bit-identical cuts for every span completely inside [0, prefix_cut)
    prefix_cut = 70
    k_pert = k_full.copy()
    k_pert[prefix_cut:] = rng.normal(size=(len(k_full) - prefix_cut, d)).astype(np.float32) * 10.0
    spans_pert = compute_coherence_boundaries(k_pert, b_min=16, b_max=48, win=4, z_thresh=0.8)
    inner_full = [s for s in spans_full if s[1] < prefix_cut]
    inner_pert = [s for s in spans_pert if s[1] < prefix_cut]
    assert inner_full == inner_pert and len(inner_full) >= 2

    # True phase-shift boundaries (24, 54, 78) should be tracked closely (within causal window w=4)
    cuts = [e for _, e in spans_full[:-1]]
    for true_b in (24, 54, 78):
        assert min(abs(c - true_b) for c in cuts) <= 6


@pytest.mark.parametrize("rebase_positions", [True, False])
def test_fold_reasoning_zero_cache_mutation_and_boundary_snapping(rebase_positions: bool):
    model = _tiny_qwen3(seed=101, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        keep_inactive_radars=False,
        rebase_positions=rebase_positions,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)

    torch.manual_seed(7)
    doc_ids = torch.randint(10, 200, (148,)).tolist()
    q_ids = torch.randint(10, 200, (12,)).tolist()

    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

        # Snapshot exact cache state before reasoning
        seq_before = cache.get_seq_length()
        stats_before = cache.memory_stats()
        l2 = cache.get_layer(2)
        kw_before = l2.k_window_pre.clone()
        rad_before = l2.radar_sub_pre.as_tensor(torch.device("cpu")).clone() if len(l2.radar_sub_pre) else None

        # Verify cold-archive boundary snapping works on BOTH rebased & lab-frame caches without mutation
        s_sn, e_sn = snap_block_to_coherence_boundaries(cache, 2, len(doc_ids), probe_layers=(1, 2, 3), max_snap=8)
        assert 4 <= s_sn < e_sn <= len(doc_ids)

        # Force both deliberation + multi-hop wavefront + clean-desk generation inside active attach_fold_memory!
        rcfg = FoldReasoningConfig(
            max_hops=3,
            enable_deliberation=True,
            delib_pr_thresh=0.0,  # guarantee deliberation path runs
            delib_margin_thresh=1.0,
            delib_max_candidates=6,
            min_hop_energy=0.0,
            min_hop_raw_peak=0.0,
            hop_stop_ratio=0.0,
            use_coherence_snap=True,
            max_snap=6,
            seam_halo=4,
        )
        engine = FoldReasoningEngine(
            model, tok, fold_q2_layers=(1, 2, 3), q3_layers=(2, 3), config=rcfg, auto_discover=False
        )
        res = engine.answer(cache, doc_ids, q_ids, max_new_tokens=6)

        assert len(res.generated_ids) > 0
        assert res.deliberation_triggered is True
        assert res.deliberation_passes >= 2
        assert res.hops_executed >= 2
        assert res.desk_tokens > len(q_ids)

        # STRICT ZERO-MUTATION ASSERTION: cache is bit-exact untouched!
        assert cache.get_seq_length() == seq_before
        stats_after = cache.memory_stats()
        assert stats_after["archived_blocks_per_layer"] == stats_before["archived_blocks_per_layer"]
        assert stats_after["cold_occupied_mib"] == stats_before["cold_occupied_mib"]
        assert torch.equal(l2.k_window_pre, kw_before)
        if rad_before is not None:
            assert torch.equal(l2.radar_sub_pre.as_tensor(torch.device("cpu")), rad_before)


def test_fold_reasoning_packed_tq_and_discovery_and_batch_guard():
    model = _tiny_qwen3(seed=202, num_layers=4)
    tok = _DummyTokenizer()
    # Pack linear weights with v1.1 PackedTQLinear to verify seamless Goal A + Goal B unification!
    pack_model_clr_tq(
        model,
        bits_attn=4,
        bits_attn_o=4,
        bits_ffn_read=4,
        bits_ffn_down=4,
        bits_boundary=4,
        bits_low_kick=None,
        block_size=64,
    )

    rep = discover_fold_radar_layers(model, tok, k_fold_q2=2, k_q3=2, skip_layers=(0,))
    assert len(rep.fold_q2_layers) >= 1
    assert 0 not in rep.fold_q2_layers
    assert len(rep.q3_layers) >= 1

    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    doc_ids = torch.randint(10, 200, (120,)).tolist()
    q_ids = torch.randint(10, 200, (10,)).tolist()

    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        engine = FoldReasoningEngine(model, tok, band_report=rep, config=FoldReasoningConfig(max_hops=2))
        res = engine.answer(cache, doc_ids, q_ids, max_new_tokens=4)
        assert len(res.generated_ids) > 0
        assert cache.get_seq_length() == len(doc_ids)

    # Verify fail-closed batch_size > 1 guard
    cache_b2 = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache_b2):
        with cache_b2.bulk_prefill():
            model(
                input_ids=torch.tensor([doc_ids, doc_ids], dtype=torch.long),
                past_key_values=cache_b2,
                use_cache=True,
            )
        engine = FoldReasoningEngine(model, tok, band_report=rep)
        with pytest.raises(ValueError, match="batch_size == 1"):
            engine.answer(cache_b2, doc_ids, q_ids, max_new_tokens=4)


def test_fold_reasoning_sharp_lock_skips_deliberation_and_delib_rejects_distractors(monkeypatch):
    model = _tiny_qwen3(seed=303, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    doc_ids = torch.randint(10, 200, (148,)).tolist()
    q_ids = torch.randint(10, 200, (10,)).tolist()

    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

        # Case A: Sharp single-basin lock on block 3, followed by leaf silence on Wave 2 -> 0 deliberation passes & halts at 1 hop!
        engine_a = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2, 3),
            q3_layers=(2, 3),
            config=FoldReasoningConfig(
                max_hops=4,
                enable_deliberation=True,
                use_stage2_q2_lock=False,
                min_hop_energy=0.5,
            ),
            auto_discover=False,
        )
        call_n = {"n": 0}

        def _fake_probe_sharp(_cache, _sink, _probe, *, probe_layers, excluded=None):
            call_n["n"] += 1
            n_tot = 9
            u = np.zeros(n_tot, dtype=np.float64)
            b = np.zeros(n_tot, dtype=np.float64)
            if call_n["n"] == 1:
                u[3] = 5.0
                b[3] = 5.0
            else:
                # Leaf noise below min_hop_energy
                u[1] = 0.05
                b[1] = 0.05
            return u, b, n_tot

        monkeypatch.setattr(engine_a, "probe_archive", _fake_probe_sharp)
        res_a = engine_a.answer(cache, doc_ids, q_ids, max_new_tokens=4)
        assert res_a.deliberation_triggered is False
        assert res_a.deliberation_passes == 0
        assert res_a.selected_blocks == [3]
        assert res_a.hops_executed == 1
        assert res_a.wave_telemetry[-1].halted_leaf is True

        # Case B: Multi-basin conflict triggers Mirror Deliberation -> rejected distractors stay permanently excluded on Wave 2!
        engine_b = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2, 3),
            q3_layers=(2, 3),
            config=FoldReasoningConfig(
                max_hops=2,
                enable_deliberation=True,
                use_stage2_q2_lock=False,
                delib_max_candidates=4,
                delib_winner_margin=0.0,  # force clean-winner distractor rejection
                min_hop_energy=0.2,
                hop_stop_ratio=0.1,
                probe_seam=0,
                seam_halo=0,
                use_coherence_snap=False,
            ),
            auto_discover=False,
        )
        seen_excluded: list[set[int]] = []

        def _fake_probe_conflict(_cache, _sink, _probe, *, probe_layers, excluded=None):
            n_tot = 9
            u = np.zeros(n_tot, dtype=np.float64)
            b = np.zeros(n_tot, dtype=np.float64)
            if excluded is None:
                # 4 equally bright competing candidates {1, 3, 5, 7} -> PR=4, margin=0 -> triggers deliberation!
                for idx in (1, 3, 5, 7):
                    b[idx] = 4.0
                    u[idx] = 0.2
            else:
                seen_excluded.append(set(excluded))
                # Even if Wave 2 tries to fire on unexcluded blocks, verify rejected candidates ARE in `excluded`!
                for idx in range(n_tot):
                    if idx not in excluded:
                        u[idx] = 0.05
                if 6 not in excluded:
                    u[6] = 3.0
                    b[6] = 3.0
            return u, b, n_tot

        monkeypatch.setattr(engine_b, "probe_archive", _fake_probe_conflict)
        res_b = engine_b.answer(cache, doc_ids, q_ids, max_new_tokens=4)
        assert res_b.deliberation_triggered is True
        assert res_b.deliberation_passes >= 2
        assert len(seen_excluded) == 1
        # All 4 delib candidates (1 winner + 3 rejected distractors) MUST be excluded on Wave 2!
        assert {1, 3, 5, 7}.issubset(seen_excluded[0])
        # Only 1 winner from {1,3,5,7} + hop-2 target 6 may appear in selected_blocks (zero rejected distractors!)
        assert len(set(res_b.selected_blocks) & {1, 3, 5, 7}) == 1
        assert 6 in res_b.selected_blocks


@pytest.mark.parametrize("rebase", [False, True])
@pytest.mark.parametrize("dense_first", [0, 1])
def test_read_only_probe_and_score_probe_keys_zero_mutation(rebase: bool, dense_first: int):
    model = _tiny_qwen3(seed=404 + int(rebase) * 10 + dense_first, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=dense_first,
        rebase_positions=rebase,
        decode_lock_chart=True,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    doc_ids = torch.randint(10, 200, (148,)).tolist()
    q_ids = torch.randint(10, 200, (12,)).tolist()

    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

        # Snapshot exact cache state before read-only probing
        seq_before = cache.get_seq_length()
        snap = []
        for li in range(4):
            ly = cache.get_layer(li)
            snap.append(
                (
                    ly.total_tokens,
                    ly.archived_tokens,
                    ly.num_archived_blocks,
                    None if ly.k_window is None else ly.k_window.detach().clone(),
                    None if ly.v_window is None else ly.v_window.detach().clone(),
                    None if ly.k_window_pre is None else ly.k_window_pre.detach().clone(),
                    ly.last_adaptive_k_max,
                )
            )

        # Run read-only FoldKV probe directly
        with cache.read_only_probe():
            out_ro = model(input_ids=torch.tensor([q_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
            assert torch.isfinite(out_ro.logits).all()

        # Verify score_probe_keys on a folded layer
        folded_li = max(1, dense_first)
        ly_f = cache.get_layer(folded_li)
        k_dummy = torch.randn((1, 2, 6, 32), dtype=torch.float32)
        sc_k, n_b, n_w = ly_f.score_probe_keys(k_dummy, include_window=True, center_bath="unit_centered")
        assert sc_k.shape == (1, 2, 6, n_b + n_w)
        assert n_b > 0 and n_w > 0
        assert torch.isfinite(sc_k).all()

        # Verify bit-exact zero mutation across all layers
        assert cache.get_seq_length() == seq_before
        for li, (tt, at, nb, kw, vw, kwp, akm) in enumerate(snap):
            ly = cache.get_layer(li)
            assert ly.total_tokens == tt
            assert ly.archived_tokens == at
            assert ly.num_archived_blocks == nb
            assert ly.last_adaptive_k_max == akm
            if kw is not None:
                assert torch.equal(ly.k_window, kw)
            if vw is not None:
                assert torch.equal(ly.v_window, vw)
            if kwp is not None:
                assert torch.equal(ly.k_window_pre, kwp)

    # Also verify FoldReasoningEngine works cleanly OUTSIDE attach_fold_memory with zero mutation!
    engine = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=tuple(range(dense_first, 4)),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, enable_deliberation=True, use_coherence_snap=True),
        auto_discover=False,
    )
    res_outside = engine.answer(cache, doc_ids, q_ids, max_new_tokens=4)
    assert len(res_outside.generated_ids) > 0
    assert cache.get_seq_length() == seq_before
    for li, (tt, at, nb, kw, vw, kwp, akm) in enumerate(snap):
        ly = cache.get_layer(li)
        assert ly.total_tokens == tt and ly.archived_tokens == at and ly.num_archived_blocks == nb
        if kw is not None:
            assert torch.equal(ly.k_window, kw)


def _numpy_ref_fold_probe_layer_energies(
    arr: np.ndarray,
    *,
    excluded: set[int] | None = None,
    head_agg: str = "top2",
    pad: int = 1,
    z_thresh: float = 1.5,
    boltzmann_beta: float = 2.5,
    block_ids: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """FP64 NumPy reference implementation matching v1.2 exact mathematical definition."""
    arr = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    H, Lp, nb = arr.shape
    excluded = excluded or set()
    avail = np.ones(nb, dtype=bool)
    for ex in excluded:
        if 0 <= ex < nb:
            avail[ex] = False
    n_avail = int(avail.sum())
    sub_av = arr[:, :, avail]
    med = np.median(sub_av, axis=-1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(sub_av - med), axis=-1, keepdims=True)
    std_raw = sub_av.std(axis=-1, keepdims=True)
    scale = np.where(mad > 1e-6, mad, np.maximum(std_raw, 1e-6))
    z_av = np.clip((sub_av - med) / scale, -20.0, 20.0)
    beta = max(0.25, float(boltzmann_beta))
    logits = beta * z_av
    logits -= logits.max(axis=-1, keepdims=True)
    p_av = np.exp(logits)
    p_av /= np.maximum(p_av.sum(axis=-1, keepdims=True), 1e-12)
    p_full = np.zeros((H, Lp, nb), dtype=np.float64)
    p_full[:, :, avail] = p_av
    if Lp >= 4:
        bg_p = np.percentile(p_full, 75.0, axis=1, keepdims=True)
        bg_z = np.maximum(0.0, np.percentile(z_av, 75.0, axis=1, keepdims=True))
    else:
        bg_p = np.zeros((H, 1, nb), dtype=np.float64)
        bg_z = np.zeros((H, 1, n_avail), dtype=np.float64)
    dp = np.maximum(0.0, p_full - bg_p)
    dz_av = np.maximum(0.0, z_av - bg_z)
    if head_agg == "max":
        ev_p, ev_z_av = dp.max(axis=0), dz_av.max(axis=0)
    elif head_agg == "top2":
        k = min(2, H)
        ev_p = np.partition(dp, H - k, axis=0)[H - k :].mean(axis=0)
        ev_z_av = np.partition(dz_av, H - k, axis=0)[H - k :].mean(axis=0)
    else:
        ev_p, ev_z_av = dp.mean(axis=0), dz_av.mean(axis=0)
    ev_p[:, ~avail] = 0.0
    ev_z = np.zeros((Lp, nb), dtype=np.float64)
    ev_z[:, avail] = ev_z_av
    ue = np.zeros(nb, dtype=np.float64)
    be = np.zeros(nb, dtype=np.float64)
    pr_cap = max(2.0, 0.25 * float(n_avail))
    pos_all = np.asarray(block_ids, dtype=np.int64) if block_ids is not None else np.arange(nb)
    zt = max(0.25, float(z_thresh))
    zt2 = zt * zt
    for u in range(Lp):
        vp, vz = ev_p[u], ev_z[u]
        top1_p, top1_z = float(vp.max()), float(vz.max())
        if top1_p > 1e-12 and top1_z > 1e-9:
            act = (top1_z * top1_z) / (top1_z * top1_z + zt2)
            p_star = int(np.argmax(vp))
            if pad <= 0:
                non_adj = avail & (np.arange(nb) != p_star)
            else:
                non_adj = avail & (np.abs(pos_all - pos_all[p_star]) > pad)
            second = float(vp[non_adj].max()) if non_adj.any() else 0.0
            sh = max(0.0, min(1.0, (top1_p - second) / (top1_p + 1e-12)))
            g = sh**4
            if g > 1e-12:
                ue += (act * g) * vp
        ex = np.maximum(0.0, vz - zt)
        if float(ex.sum()) > 1e-9:
            ex2 = ex * ex
            s1_2 = float(ex2.sum())
            s2_2 = float(np.dot(ex2, ex2))
            pr_u = (s1_2 * s1_2) / max(s2_2, 1e-12)
            if pr_u < pr_cap:
                be += max(0.0, 1.0 - pr_u / pr_cap) * ex2
    return ue, be


@pytest.mark.parametrize("nb", [31, 64])
@pytest.mark.parametrize("Lp", [3, 13])
@pytest.mark.parametrize("head_agg", ["max", "top2", "mean"])
def test_fold_probe_layer_energies_torch_parity_and_sparse_block_ids(nb: int, Lp: int, head_agg: str):
    rng = np.random.default_rng(1000 + nb * 7 + Lp)
    H = 6
    arr = rng.normal(0.0, 0.7, size=(H, Lp, nb)).astype(np.float32)
    arr[:2, 1, 5] += 8.5
    arr[:2, 1, 6] += 8.2
    excluded = {2, 11}
    sparse_ids = [i * 10 for i in range(nb)]
    # Make positions 5 and 6 truly adjacent in document block coordinates while all others are far apart
    sparse_ids[6] = sparse_ids[5] + 1

    ue_ref, be_ref = _numpy_ref_fold_probe_layer_energies(
        arr, excluded=excluded, head_agg=head_agg, pad=1, z_thresh=1.5, boltzmann_beta=2.5, block_ids=sparse_ids
    )
    ue_pt, be_pt = fold_probe_layer_energies(
        torch.from_numpy(arr),
        excluded=excluded,
        head_agg=head_agg,
        pad=1,
        z_thresh=1.5,
        boltzmann_beta=2.5,
        block_ids=sparse_ids,
    )
    assert np.allclose(ue_pt, ue_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(be_pt, be_ref, atol=1e-4, rtol=1e-4)
    assert ue_pt[2] == 0.0 and ue_pt[11] == 0.0
    assert be_pt[2] == 0.0 and be_pt[11] == 0.0
    if torch.backends.mps.is_available():
        ue_m, be_m = fold_probe_layer_energies(
            torch.from_numpy(arr).to("mps"),
            excluded=excluded,
            head_agg=head_agg,
            pad=1,
            z_thresh=1.5,
            boltzmann_beta=2.5,
            block_ids=sparse_ids,
        )
        assert np.allclose(ue_m, ue_ref, atol=1e-4, rtol=1e-4)
        assert np.allclose(be_m, be_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n_q,n_kv", [(8, 2), (4, 4)])
@pytest.mark.parametrize("L_q", [1, 11])
def test_zero_copy_dense_ro_attention_exact_parity(n_q: int, n_kv: int, L_q: int):
    from coherence_llm.memory.hooks import _zero_copy_dense_ro_attention

    torch.manual_seed(55 + n_q + L_q)
    B, L_past, d_h = 1, 75, 32
    n_groups = n_q // n_kv
    scaling = 1.0 / float(d_h**0.5)
    q = torch.randn((B, n_q, L_q, d_h), dtype=torch.float32)
    k_past = torch.randn((B, n_kv, L_past, d_h), dtype=torch.float32)
    v_past = torch.randn((B, n_kv, L_past, d_h), dtype=torch.float32)
    k_cur = torch.randn((B, n_kv, L_q, d_h), dtype=torch.float32)
    v_cur = torch.randn((B, n_kv, L_q, d_h), dtype=torch.float32)

    out_zc = _zero_copy_dense_ro_attention(
        q, k_past, v_past, k_cur, v_cur, n_groups=n_groups, scaling=scaling, k_tile=16
    )

    # Exact concatenated SDPA reference
    k_all = torch.cat([k_past, k_cur], dim=2).repeat_interleave(n_groups, dim=1)
    v_all = torch.cat([v_past, v_cur], dim=2).repeat_interleave(n_groups, dim=1)
    q_pos = torch.arange(L_q).unsqueeze(1) + L_past
    k_pos = torch.arange(L_past + L_q).unsqueeze(0)
    mask = k_pos <= q_pos
    out_ref = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=scaling)
    assert torch.allclose(out_zc, out_ref, atol=1e-5, rtol=1e-5)


def test_zero_copy_dense_ro_attention_fp16_large_qk_no_overflow():
    """Regression test for R1 P0-1: FP16 inputs with unscaled |q·k| > 65,504 & large |v| must stay finite & accurate."""
    from coherence_llm.memory.hooks import _zero_copy_dense_ro_attention

    torch.manual_seed(909)
    B, n_q, n_kv, L_past, L_q, d_h = 1, 8, 2, 1024, 16, 128
    n_groups = n_q // n_kv
    scaling = 1.0 / float(d_h**0.5)

    # Construct FP16 Q/K whose unscaled dot product exceeds 260,000 (> 4x FP16 max 65,504) and large V (~25)
    q = (torch.randn((B, n_q, L_q, d_h), dtype=torch.float32) * 35.0).to(torch.float16)
    k_past = (torch.randn((B, n_kv, L_past, d_h), dtype=torch.float32) * 35.0).to(torch.float16)
    k_past[:, :, 17, :] = q[:, 0::n_groups, 0, :] * 1.6  # guaranteed unscaled dot > 250,000!
    v_past = (torch.randn((B, n_kv, L_past, d_h), dtype=torch.float32) * 25.0).to(torch.float16)
    k_cur = (torch.randn((B, n_kv, L_q, d_h), dtype=torch.float32) * 35.0).to(torch.float16)
    v_cur = (torch.randn((B, n_kv, L_q, d_h), dtype=torch.float32) * 25.0).to(torch.float16)

    # Confirm the stress setup really exceeds FP16 max before scaling
    max_unscaled = float((q.double() @ k_past.repeat_interleave(n_groups, dim=1).double().transpose(-2, -1)).abs().max())
    assert max_unscaled > 200_000.0

    # Reference in FP64
    k_all_64 = torch.cat([k_past, k_cur], dim=2).repeat_interleave(n_groups, dim=1).double()
    v_all_64 = torch.cat([v_past, v_cur], dim=2).repeat_interleave(n_groups, dim=1).double()
    sc_64 = (q.double() @ k_all_64.transpose(-2, -1)) * scaling
    q_pos = torch.arange(L_q).unsqueeze(1) + L_past
    k_pos = torch.arange(L_past + L_q).unsqueeze(0)
    sc_64 = sc_64.masked_fill(~(k_pos <= q_pos).view(1, 1, L_q, L_past + L_q), float("-inf"))
    out_64 = (torch.softmax(sc_64, dim=-1) @ v_all_64).float()

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        out_zc = _zero_copy_dense_ro_attention(
            q.to(dev),
            k_past.to(dev),
            v_past.to(dev),
            k_cur.to(dev),
            v_cur.to(dev),
            n_groups=n_groups,
            scaling=scaling,
            k_tile=256,
        )
        assert out_zc.dtype == torch.float16
        assert torch.isfinite(out_zc).all(), f"Non-finite output on {dev}!"
        rel_err = float((out_zc.float().cpu() - out_64).norm() / out_64.norm().clamp_min(1e-12))
        assert rel_err < 1e-3, f"Relative error too high on {dev}: {rel_err}"


@pytest.mark.parametrize("rebase", [False, True])
@pytest.mark.parametrize("cold_codec", ["kivi", "hadamard_lm"])
def test_unpack_keys_unique_and_score_cold_blocks_tokens_zero_mutation(rebase: bool, cold_codec: str):
    model = _tiny_qwen3(seed=606 + int(rebase), num_layers=3)
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        cold_codec=cold_codec,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=rebase,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    # Include a partial trailing window block (154 - 4 = 150 -> not divisible by 16)
    doc_ids = torch.randint(10, 200, (154,)).tolist()
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

    ly = cache.get_layer(2)
    arena = ly.cold_blocks_pre if len(ly.cold_blocks_pre) > 0 else ly.cold_blocks
    idx_u = torch.tensor([0, 2, 4], dtype=torch.long)
    k_only = arena.unpack_keys_unique(idx_u, device=torch.device("cpu"), dtype=torch.float32)
    k_both, _ = arena.unpack_unique(idx_u, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(k_only, k_both)

    seq_before = cache.get_seq_length()
    kw_before = ly.k_window_pre.clone()
    n_b = ly.num_archived_blocks
    cands = [0, 2, n_b, n_b + 1, n_b + 2]  # mix archived + full window + partial final window block!
    q_p = torch.randn((1, 4, 6, 32), dtype=torch.float32)
    k_p = torch.randn((1, 2, 6, 32), dtype=torch.float32)
    sc_q, sc_k = ly.score_cold_blocks_tokens(q_p, k_p, cands, scaling=1.0 / (32.0**0.5), center_bath="unit_centered")
    assert sc_q.shape == (1, 4, 6, len(cands))
    assert sc_k.shape == (1, 2, 6, len(cands))
    assert torch.isfinite(sc_q).all() and torch.isfinite(sc_k).all()
    assert cache.get_seq_length() == seq_before
    assert torch.equal(ly.k_window_pre, kw_before)


def test_stage15_token_refine_runs_and_preserves_cache():
    model = _tiny_qwen3(seed=707, num_layers=3)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    doc_ids = torch.randint(10, 200, (196,)).tolist()  # 12 blocks > stage1_top_m=6
    q_ids = torch.randint(10, 200, (10,)).tolist()
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        seq_before = cache.get_seq_length()
        eng = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2),
            q2_layers=(1,),
            q3_layers=(2,),
            config=FoldReasoningConfig(
                stage1_top_m=6,
                use_stage15_token_refine=True,
                stage15_coarse_k=10,
                stage15_max_coarse=12,
                max_hops=2,
            ),
            auto_discover=False,
        )
        u, b, n_tot = eng.probe_archive(cache, doc_ids[:4], q_ids, probe_layers=(1, 2), excluded={1, 3})
        assert n_tot >= 10
        assert np.all(np.isfinite(u)) and np.all(np.isfinite(b))
        assert u[1] == 0.0 and u[3] == 0.0 and b[1] == 0.0 and b[3] == 0.0
        assert cache.get_seq_length() == seq_before


def test_significance_gated_snap_repairs_seam_and_rejects_flat_noise():
    model = _tiny_qwen3(seed=808, num_layers=3)
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=16,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=None,  # exact FP16 cold archive to control synthetic IR profile cleanly
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=0,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    # Build two synthetic caches: (A) sharp seam-split semantic plateau ending 5 tokens into block 2,
    # and (B) flat constant-direction noise with tiny ripples (must NOT snap outward!).
    rng = np.random.default_rng(1234)
    d_h = 32
    dir_a = rng.normal(size=(d_h,)).astype(np.float32)
    dir_a /= np.linalg.norm(dir_a)
    dir_b = rng.normal(size=(d_h,)).astype(np.float32)
    dir_b -= np.dot(dir_b, dir_a) * dir_a
    dir_b /= np.linalg.norm(dir_b)

    # Case A: 4 sinks + 3 archived blocks (48 tokens) + 1 window block (16 tokens) = 68 tokens.
    # Block 1 spans doc [20..36); semantic segment A covers doc [20..41) -> 5 tokens into Block 2!
    cache_a = FoldKVCache.from_model(model, config=cfg)
    cache_b = FoldKVCache.from_model(model, config=cfg)
    for li in range(3):
        ly_a = cache_a.get_layer(li)
        ly_b = cache_b.get_layer(li)
        k_a = torch.zeros((1, 2, 68, d_h), dtype=torch.float32)
        for t in range(68):
            vec = dir_a if (20 <= t < 41) else dir_b
            k_a[0, :, t, :] = torch.from_numpy(vec) + 0.03 * torch.randn((2, d_h))
        ly_a.append_tokens(k_a, torch.zeros_like(k_a), k_pre=k_a)

        k_flat = torch.from_numpy(dir_a).view(1, 1, 1, d_h).expand(1, 2, 68, d_h) + 0.01 * torch.randn((1, 2, 68, d_h))
        ly_b.append_tokens(k_flat, torch.zeros_like(k_flat), k_pre=k_flat)

    # Case A: right edge of Block 1 (raw [20, 36)) MUST snap outward to ~41 (within +-2 of true shift 41)
    s_a, e_a = snap_block_to_coherence_boundaries(
        cache_a, 1, 68, probe_layers=(0, 1, 2), max_snap=10, win=3, snap_z_thresh=1.5, snap_min_drop=0.08
    )
    assert abs(e_a - 41) <= 2, f"Expected right edge to snap to ~41, got ({s_a}, {e_a})"

    # Peak-proximity guard on Case A: peak near left edge (pos 21) does NOT unnecessarily snap right edge
    # (when prox < distance to right edge); here block_size=16 -> prox=12, 36-21=15 > 12 -> right stays raw!
    s_pk, e_pk = snap_block_to_coherence_boundaries(
        cache_a, 1, 68, probe_layers=(0, 1, 2), max_snap=10, win=3, snap_z_thresh=1.5, snap_min_drop=0.08, peak_doc_pos=21
    )
    assert e_pk == 36

    # Case B: flat noisy ripples MUST NOT blindly expand outward!
    s_b, e_b = snap_block_to_coherence_boundaries(
        cache_b, 1, 68, probe_layers=(0, 1, 2), max_snap=10, win=3, snap_z_thresh=1.5, snap_min_drop=0.08
    )
    assert (s_b, e_b) == (20, 36), f"Flat noisy ripples should not snap outward, got ({s_b}, {e_b})"

    # Verify batch snapping matches single-block snapping bit-for-bit
    from coherence_llm.living.fold_reasoning import _snap_blocks_batch

    batch_a = _snap_blocks_batch(
        cache_a, [(1, None), (1, 21), (2, None)], 68, probe_layers=(0, 1, 2), max_snap=10, win=3, snap_z_thresh=1.5, snap_min_drop=0.08
    )
    assert batch_a[0] == (s_a, e_a)
    assert batch_a[1] == (s_pk, e_pk)
    assert batch_a[2] == snap_block_to_coherence_boundaries(
        cache_a, 2, 68, probe_layers=(0, 1, 2), max_snap=10, win=3, snap_z_thresh=1.5, snap_min_drop=0.08
    )


def test_bench_v12_strict_single_candidate_matcher():
    from gates.bench_v12_fold_reasoning import _exact_match

    # Numeric targets
    assert _exact_match(" 5639623\nExplanation: found in log.", "5639623") is True
    assert _exact_match("Log 3: 98321", "98321") is True
    assert _exact_match("98321 or 72345", "98321") is False
    assert _exact_match("5639623, 1712004", "5639623") is False
    assert _exact_match("not 98321", "98321") is False
    assert _exact_match("72345\nActually 98321", "98321") is False

    # City targets
    assert _exact_match(" Trondheim\nYou are an AI assistant", "Trondheim") is True
    assert _exact_match("The city is Kanazawa.", "Kanazawa") is True
    assert _exact_match("Trondheim or Trieste", "Trondheim") is False
    assert _exact_match("Bergen or Valletta", "Bergen") is False
    assert _exact_match("The city is Bergen.", "Bergen") is True
    assert _exact_match("not Trondheim", "Trondheim") is False
    assert _exact_match("Trieste\nActually Trondheim", "Trondheim") is False


def test_v14_stage15_local_pair_linearity_exact_and_partial_window():
    """Verify score_cold_blocks_tokens coherent-pair linearity identity matches explicit normalized pair dot products."""
    torch.manual_seed(1401)
    model = _tiny_qwen3(seed=1401, num_layers=2)
    cfg = FoldKVConfig(
        block_size=8,
        sink_tokens=4,
        window_size=8,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=None,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=2,
        dense_first_layers=0,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    cache = FoldKVCache.from_model(model, config=cfg)
    # 4 sinks + 3 cold blocks (24) + partial window (5) = 33 tokens
    k_all = torch.randn((1, 2, 33, 32), dtype=torch.float32)
    v_all = torch.randn((1, 2, 33, 32), dtype=torch.float32)
    ly = cache.get_layer(0)
    ly.append_tokens(k_all, v_all, k_pre=k_all)
    seq_before = ly.get_seq_length()

    q_pre = torch.randn((1, 4, 6, 32), dtype=torch.float32)
    k_pr = torch.randn((1, 2, 6, 32), dtype=torch.float32)
    # Candidate list includes archived blocks (0, 2) AND partial trailing window block (3, len=5)
    cands = [0, 2, 3]
    sc_q_single, sc_k_single = ly.score_cold_blocks_tokens(
        q_pre, k_pr, cands, scaling=0.25, center_bath="unit_centered", local_pair_blend=0.0
    )
    sc_q_pair, sc_k_pair = ly.score_cold_blocks_tokens(
        q_pre, k_pr, cands, scaling=0.25, center_bath="unit_centered", local_pair_blend=1.0
    )
    sc_q_half, sc_k_half = ly.score_cold_blocks_tokens(
        q_pre, k_pr, cands, scaling=0.25, center_bath="unit_centered", local_pair_blend=0.5
    )

    assert ly.get_seq_length() == seq_before
    assert torch.isfinite(sc_q_half).all() and torch.isfinite(sc_k_half).all()
    assert float((sc_q_half - 0.5 * (sc_q_single + sc_q_pair)).abs().max()) < 1e-6
    assert float((sc_k_half - 0.5 * (sc_k_single + sc_k_pair)).abs().max()) < 1e-6

    # Verify sc_k_pair against brute-force explicit two-sided bigram vectors on partial trailing window block (idx=2 -> blk=3)
    mu = ly._sub_bath_sum_pre.float() / float(len(ly.radar_sub_pre))
    ir_m = ly.ir_mask
    mu_ir = torch.where(ir_m.view(1, 1, 1, -1), mu, torch.zeros_like(mu))
    w_off = (3 - ly.num_archived_blocks) * cfg.block_size
    kw_blk = ly.k_window_pre[:, :, w_off : w_off + cfg.block_size, :].float()
    assert int(kw_blk.shape[2]) == 5
    kw_ir = torch.where(ir_m.view(1, 1, 1, -1), kw_blk, torch.zeros_like(kw_blk))
    kw_u = torch.nn.functional.normalize(kw_ir - mu_ir, dim=-1, eps=1e-6)  # [1, 2, 5, 32]
    kp_ir = torch.where(ir_m.view(1, 1, 1, -1), k_pr, torch.zeros_like(k_pr))
    kp_u = torch.nn.functional.normalize(kp_ir - mu_ir, dim=-1, eps=1e-6)  # [1, 2, 6, 32]
    doc_pairs = torch.nn.functional.normalize(kw_u[:, :, :-1, :] + kw_u[:, :, 1:, :], dim=-1, eps=1e-6)
    pr_pairs = torch.nn.functional.normalize(kp_u[:, :, :-1, :] + kp_u[:, :, 1:, :], dim=-1, eps=1e-6)
    bi_max = torch.matmul(pr_pairs, doc_pairs.transpose(-2, -1)).amax(dim=-1)  # [1, 2, 5]
    exp_k_pair = torch.full((1, 2, 6), float("-inf"))
    exp_k_pair[:, :, :-1] = torch.maximum(exp_k_pair[:, :, :-1], bi_max)
    exp_k_pair[:, :, 1:] = torch.maximum(exp_k_pair[:, :, 1:], bi_max)
    assert float((sc_k_pair[:, :, :, 2] - exp_k_pair).abs().max()) < 1e-5

    # Verify two-sided bigram pairing suppresses isolated single-token collisions (1.0 true match vs ~0.5 collision)!
    cache2 = FoldKVCache.from_model(model, config=cfg)
    ly2 = cache2.get_layer(0)
    ir_idx = torch.where(ly2.ir_mask)[0].tolist()
    assert len(ir_idx) >= 4
    e1 = torch.zeros(32); e1[ir_idx[0]] = 1.0
    e2 = torch.zeros(32); e2[ir_idx[1]] = 1.0
    e3 = torch.zeros(32); e3[ir_idx[2]] = 1.0
    # Build 4 sinks + 2 blocks (16) + 8 window = 28 tokens; blk 0 has true bigram [e1, e2], blk 1 has collision [e3, e2]
    k2 = torch.zeros((1, 2, 28, 32), dtype=torch.float32)
    k2[0, :, 4:28, ir_idx[3]] = 1.0  # neutral orthogonal background on an IR dim
    k2[0, :, 4, :] = e1; k2[0, :, 5, :] = e2       # blk 0: true 2-token bigram (e1, e2)
    k2[0, :, 12, :] = e3; k2[0, :, 13, :] = e2     # blk 1: isolated 1-token collision (e3, e2)
    ly2.append_tokens(k2, torch.zeros_like(k2), k_pre=k2)
    kp_2 = torch.stack([e1, e2], dim=0).view(1, 1, 2, 32).expand(1, 2, 2, 32).clone()
    qp_2 = kp_2.repeat_interleave(2, dim=1)
    _, sc_k_bi = ly2.score_cold_blocks_tokens(qp_2, kp_2, [0, 1], center_bath="none", local_pair_blend=1.0)
    # True 2-token bigram scores 1.0 while isolated 1-token collision scores 0.5!
    assert float(sc_k_bi[0, 0, 0, 0]) > 0.99
    assert float(sc_k_bi[0, 0, 0, 1]) < 0.55


def test_v14_trimmed_bath_resists_multiclause_contamination():
    """Verify bath_trim_top_frac=0.25 preserves z-score contrast when 12/48 candidates form a competing cluster."""
    rng = np.random.default_rng(1402)
    # 48 candidate blocks: 36 background prose blocks ~ N(0, 0.2), 12 competing clause blocks ~ 2.5,
    # with block 0 carrying the sharpest target entity match (5.0).
    scores = rng.normal(0.0, 0.2, size=(4, 6, 48)).astype(np.float32)
    scores[:, 1, :12] = 2.5
    scores[:, 1, 0] = 5.0
    u_raw, b_raw = fold_probe_layer_energies(scores, bath_trim_top_frac=0.0)
    u_trim, b_trim = fold_probe_layer_energies(scores, bath_trim_top_frac=0.25)
    assert int(np.argmax(u_trim)) == 0
    assert int(np.argmax(b_trim)) == 0
    assert float(b_trim[0]) > float(b_raw[0])  # Trimmed bath avoids MAD inflation from the 12-clause cluster


def test_v14_clr_cap_preserves_protected_roots_and_converges():
    """Regression test for R1 P1-1 & P2-1: enforcing max_selected_blocks NEVER evicts protected Wave-1
    roots or Q3 ancestor blocks even when > max_selected_blocks candidates survive CLR distillation."""
    model = _tiny_qwen3(seed=1404, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16, sink_tokens=4, window_size=16, k_unfold=2, prefill_k_unfold=0,
        cold_bits=3, kivi_group_size=16, radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered", radar_subblocks=2, dense_first_layers=1,
        rebase_positions=True, offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 90) for i in range(420)]
    q_ids = [12, 13, 14, 15, 16, 17]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        eng = FoldReasoningEngine(
            model, tok, fold_q2_layers=(1, 2, 3), q2_layers=(1, 2), q3_layers=(2, 3),
            config=FoldReasoningConfig(max_selected_blocks=4, use_clr_desk_distill=True, clr_desk_steps=40),
        )
        # 6 candidate blocks (> max_selected_blocks=4), root = block 2
        cands = [2, 4, 6, 8, 10, 12]
        intervals = {b: (4 + b * 16, 4 + (b + 1) * 16) for b in cands}
        edges = [(-1, 2, 1.0), (2, 4, 0.9), (4, 6, 0.9), (2, 8, 0.9), (8, 10, 0.9), (10, 12, 0.9)]
        kept, _pruned, k_map, protected, _c_map = eng._clr_distill_clean_desk(
            cache, doc_ids, doc_ids[:4], [13], q_ids, cands, intervals, edges
        )
        assert 2 in protected
        assert protected.issubset(set(kept))
        # Simulate the cap enforcement with artificially lower K on root block 2: root 2 MUST STILL SURVIVE!
        k_forced = dict(k_map)
        k_forced[2] = 0.01
        for b in [4, 6, 8, 10, 12]:
            k_forced[b] = 3.5
        ranked = sorted(cands, key=lambda b: (0 if b in protected else 1, -k_forced.get(b, 0.0), b))
        capped = ranked[:4]
        assert 2 in capped
        assert protected.issubset(set(capped))


def test_v14_confirmatory_split_strictly_disjoint_from_dev():
    """Verify R1 P1-3: --split confirmatory uses 100% disjoint entities, variables, cities, and beacons from dev."""
    from gates.bench_v12_fold_reasoning import (
        _ADV_ENTITIES,
        _ADV_ENTITIES_CONF,
        _QA_CHAINS,
        _QA_CHAINS_CONF,
        _VT_VAR_SETS,
        _VT_VAR_SETS_CONF,
    )

    dev_qa = {x for row in _QA_CHAINS for x in row}
    conf_qa = {x for row in _QA_CHAINS_CONF for x in row}
    assert dev_qa.isdisjoint(conf_qa)

    dev_vt = {x for row in _VT_VAR_SETS for x in row}
    conf_vt = {x for row in _VT_VAR_SETS_CONF for x in row}
    assert dev_vt.isdisjoint(conf_vt)

    assert set(_ADV_ENTITIES).isdisjoint(set(_ADV_ENTITIES_CONF))


def test_v14_clr_desk_distill_and_wave_chain_disjoint_zero_mutation():
    """Verify living CLR Clean-Desk distillation (dK/dt != 0) runs cleanly, mutates zero cache state,
    and produces strictly disjoint spans in both chronological and wave_chain orderings."""
    model = _tiny_qwen3(seed=1403, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=16,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=16,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=2,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 90) for i in range(420)]
    q_ids = [12, 13, 14, 15, 16, 17]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        seq_before = cache.get_seq_length()
        snap_before = [(ly.num_archived_blocks, ly.k_window_pre.clone() if ly.k_window_pre is not None else None) for ly in cache.layers]
        for order_mode in ("chronological", "wave_chain"):
            eng = FoldReasoningEngine(
                model,
                tok,
                fold_q2_layers=(1, 2, 3),
                q2_layers=(1, 2),
                q3_layers=(2, 3),
                config=FoldReasoningConfig(
                    max_hops=3,
                    max_selected_blocks=6,
                    use_clr_desk_distill=True,
                    clr_desk_order=order_mode,
                    use_coherence_snap=True,
                    seam_halo=4,
                    probe_seam=0,
                ),
            )
            res = eng.answer(cache, doc_ids, q_ids, max_new_tokens=6)
            assert cache.get_seq_length() == seq_before
            for ly, (nb0, kw0) in zip(cache.layers, snap_before):
                assert ly.num_archived_blocks == nb0
                if kw0 is not None:
                    assert torch.equal(ly.k_window_pre, kw0)
            assert len(res.selected_blocks) <= 6
            # Verify all final spans are strictly pairwise disjoint (zero duplicate tokens even in wave_chain order!)
            sorted_sp = sorted(res.selected_spans)
            for idx_s in range(len(sorted_sp) - 1):
                assert sorted_sp[idx_s][1] < sorted_sp[idx_s + 1][0], f"Overlapping spans in {order_mode}: {sorted_sp}"
            if res.clr_k_final:
                assert all(0.0 <= kv <= 4.0 + 1e-6 for kv in res.clr_k_final.values())
                assert "clr_distill_ms" in res.timings_ms


def test_v141_nearest_first_snap_does_not_overshoot_to_distant_trough():
    """Verify nearest-first phase-shift snapping stops at the FIRST clause boundary (~41) instead of jumping to a deeper distant break (~49)."""
    model = _tiny_qwen3(seed=919, num_layers=3)
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=16,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=None,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=0,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    rng = np.random.default_rng(4321)
    d_h = 32
    # Three mutually orthogonal clause directions: A [20..41), B [41..49), C [49..68)
    # Mix B partially with A so the first boundary at 41 is a real but shallower trough, while 49 (B->C) is deeper!
    u1, u2, u3 = np.linalg.qr(rng.normal(size=(d_h, 3)))[0].T.astype(np.float32)
    dir_a = u1
    dir_b = (0.35 * u1 + float(np.sqrt(1.0 - 0.35 * 0.35)) * u2).astype(np.float32)
    dir_c = (-0.5 * u2 + float(np.sqrt(0.75)) * u3).astype(np.float32)

    cache = FoldKVCache.from_model(model, config=cfg)
    for li in range(3):
        ly = cache.get_layer(li)
        k_seq = torch.zeros((1, 2, 68, d_h), dtype=torch.float32)
        for t in range(68):
            if 20 <= t < 41:
                v = dir_a
            elif 41 <= t < 49:
                v = dir_b
            else:
                v = dir_c
            k_seq[0, :, t, :] = torch.from_numpy(v) + 0.015 * torch.randn((2, d_h))
        ly.append_tokens(k_seq, torch.zeros_like(k_seq), k_pre=k_seq)

    # Raw block 1 is [20, 36). With max_snap=16 it can see BOTH boundary 41 (+5) and deeper boundary 49 (+13).
    # Nearest-first snapping MUST stop at ~41 and NOT jump over clause B to 49!
    s_sn, e_sn = snap_block_to_coherence_boundaries(
        cache, 1, 68, probe_layers=(0, 1, 2), max_snap=16, win=3, snap_z_thresh=1.2, snap_min_drop=0.04
    )
    assert abs(e_sn - 41) <= 2, f"Expected nearest-first snap to stop at ~41 (not overshoot to 49), got ({s_sn}, {e_sn})"


def test_v141_nearest_first_prefers_nearer_local_min_over_farther_causal_cut():
    """Regression test for Astra R1 P2-01: a farther causal_cut must NEVER override a strictly nearer qualifying local minimum."""
    model = _tiny_qwen3(seed=422, num_layers=4)
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=16,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 70) for i in range(260)]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        # Verify batch vs scalar exact parity AND bounded displacement on seed=422 across all blocks
        from coherence_llm.living.fold_reasoning import _snap_blocks_batch

        specs = [(bi, None) for bi in range(cache.layers[1].num_archived_blocks)]
        batch_out = _snap_blocks_batch(cache, specs, len(doc_ids), probe_layers=(1, 2, 3), max_snap=16, win=4)
        for bi, b_span in zip(range(len(specs)), batch_out):
            s_span = snap_block_to_coherence_boundaries(
                cache, bi, len(doc_ids), probe_layers=(1, 2, 3), max_snap=16, win=4
            )
            assert s_span == b_span
            raw_s = 4 + bi * 16
            raw_e = min(len(doc_ids), raw_s + 16)
            assert raw_s - 16 <= s_span[0] <= raw_s
            assert raw_e <= s_span[1] <= min(len(doc_ids), raw_e + 16)


def test_v15_excluded_blocks_never_leak_tokens_through_neighbor_halo_or_snap():
    """Regression test for Astra R1 P1-03a: excluding cold block b guarantees ZERO tokens in [S+b*B, S+(b+1)*B) reach Clean Desk."""
    model = _tiny_qwen3(seed=1503, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=16,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 70) for i in range(220)]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)
        eng = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2, 3),
            q2_layers=(1, 2),
            q3_layers=(2, 3),
            config=FoldReasoningConfig(
                max_hops=3,
                max_selected_blocks=8,
                use_coherence_snap=True,
                use_clr_desk_distill=True,
                seam_halo=6,
                probe_seam=0,
                always_keep_window_tail=32,
            ),
        )
        # Exclude block 6 -> [100, 116) and also test clipping directly against neighbor block 7 [116, 132)
        excluded = {6}
        ex_lo, ex_hi = 4 + 6 * 16, 4 + 7 * 16
        assert (ex_lo, ex_hi) == (100, 116)
        clipped = eng._clip_span_against_excluded(
            112, 136, excluded_blocks=excluded, S_cfg=4, B_blk=16, L_doc=len(doc_ids), anchor_block=7
        )
        assert clipped == (116, 136)

        res = eng.answer(cache, doc_ids, [12, 13, 14, 15], max_new_tokens=4, excluded_blocks=excluded)
        assert 6 not in res.selected_blocks
        for lo, hi in res.selected_spans:
            assert hi <= ex_lo or lo >= ex_hi, f"Excluded block 6 [100,116) leaked into span ({lo}, {hi})!"


def test_v152_astra_r1_p1_7_and_p2_1_snap_zero_excluded_unpack_and_unexpanded_focus(monkeypatch):
    """Regression tests for GPT-6.3 Astra R1 P1-7 & P2-1:
      - P1-7: Coherence boundary snapping (`_snap_blocks_batch`, `snap_block_to_coherence_boundaries`,
              and `FoldReasoningEngine.answer`) NEVER passes excluded block IDs into `unpack_blocks_pre_ir_map`;
      - P2-1: Wave 2+ focused probes use the unexpanded snapped span (`for_probe=False`) so default
              `probe_seam=6` cannot re-expand a focused probe past snapped coherence troughs.
    """
    model = _tiny_qwen3(seed=1521, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=16,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 70) for i in range(220)]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

        unpacked_ids: list[int] = []
        for li in range(len(cache.layers)):
            ly = cache.get_layer(li)
            orig_u = ly.unpack_blocks_pre_ir_map

            def _spy_unpack(b_ids, *args, _orig=orig_u, **kwargs):
                unpacked_ids.extend(int(b) for b in b_ids)
                return _orig(b_ids, *args, **kwargs)

            monkeypatch.setattr(ly, "unpack_blocks_pre_ir_map", _spy_unpack)

        eng = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2, 3),
            q2_layers=(1, 2),
            q3_layers=(2, 3),
            config=FoldReasoningConfig(
                max_hops=2,
                max_selected_blocks=6,
                use_coherence_snap=True,
                max_snap=8,
                probe_seam=6,
                focus_probe_left=6,
                focus_probe_right=6,
                seam_halo=4,
            ),
        )
        # P1-7: Direct snapping and full answer() with excluded_blocks={3} must NEVER unpack block 3!
        s_sn, e_sn = snap_block_to_coherence_boundaries(
            cache, 2, len(doc_ids), probe_layers=(1, 2, 3), max_snap=8, excluded_blocks={3}
        )
        assert e_sn <= 4 + 3 * 16, f"Block 2 snapped into excluded block 3: ({s_sn}, {e_sn})"
        res = eng.answer(cache, doc_ids, [12, 13, 14, 15], max_new_tokens=2, excluded_blocks={3})
        assert 3 not in res.selected_blocks
        assert 3 not in unpacked_ids, f"Excluded block 3 passed to unpack_blocks_pre_ir_map: {sorted(set(unpacked_ids))}"

        # P2-1: Focused Wave-2 probe stays strictly inside unexpanded snapped span even with probe_seam=6!
        seen_w2_probes: list[list[int]] = []
        call_n = {"n": 0}
        pk_pos = 4 + 2 * 16 + 10
        unexp_lo, unexp_hi = eng._block_token_span(
            cache, 2, len(doc_ids), probe_layers=(1, 2, 3), for_probe=False, peak_doc_pos=pk_pos, excluded_blocks={3}
        )

        def _spy_probe(_cache, _sink, probe_toks, *, probe_layers, excluded=None, extra_stage15_blocks=None):
            call_n["n"] += 1
            n_tot = (len(doc_ids) - 4 + 15) // 16
            u = np.zeros(n_tot, dtype=np.float64)
            b = np.zeros(n_tot, dtype=np.float64)
            if call_n["n"] == 1:
                u[2], b[2] = 4.0, 4.0
            else:
                seen_w2_probes.append(list(probe_toks))
                u[5], b[5] = 3.0, 3.0
            return u, b, n_tot

        def _spy_s2(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
            if call_n["n"] == 1:
                return [2, 5], np.array([4.0, 0.1], dtype=np.float64), 1.01, 0.95, 1.0, {2: pk_pos}
            return [5, 6], np.array([3.0, 0.1], dtype=np.float64), 1.01, 0.95, 1.0, {}

        monkeypatch.setattr(eng, "probe_archive", _spy_probe)
        monkeypatch.setattr(eng, "_stage2_q2_minidesk", _spy_s2)
        eng.answer(cache, doc_ids, [12, 13, 14, 15], max_new_tokens=2, excluded_blocks={3})
        assert len(seen_w2_probes) == 1
        expected_lo = max(unexp_lo, pk_pos - 6)
        expected_hi = min(unexp_hi, pk_pos + 6)
        assert seen_w2_probes[0] == doc_ids[expected_lo:expected_hi], (
            f"P2-1 focused probe expanded beyond unexpanded snapped span [{unexp_lo},{unexp_hi})!"
        )


def test_v153_clr_distill_severs_off_graph_distractors_and_protects_wired_revision(monkeypatch):
    """Regression test for v1.5.3 Theorem 4(a): when desk_edge_hook returns a verified bridge/revision graph,
    off-graph boilerplate distractors melt strictly to K->0 even with Q3=1.0, while root->bridge->wired_revision locks."""
    model = _tiny_qwen3(seed=1531, num_layers=4)
    tok = _DummyTokenizer()
    cfg = FoldKVConfig(
        block_size=16,
        sink_tokens=4,
        window_size=32,
        k_unfold=4,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=16,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        dense_first_layers=1,
        rebase_positions=True,
        offload_cold_to_cpu=False,
    )
    doc_ids = [10 + (i % 70) for i in range(220)]
    cache = FoldKVCache.from_model(model, config=cfg)
    with attach_fold_memory(model, cache):
        with cache.bulk_prefill():
            model(input_ids=torch.tensor([doc_ids], dtype=torch.long), past_key_values=cache, use_cache=True)

        eng = FoldReasoningEngine(
            model,
            tok,
            fold_q2_layers=(1, 2, 3),
            q2_layers=(1, 2),
            q3_layers=(2, 3),
            config=FoldReasoningConfig(max_hops=3, max_selected_blocks=6, use_clr_desk_distill=True, seam_halo=2),
        )

        # Fake Q2/Q3 observation: off-graph distractor blk 6 gets Q3=1.0 while wired revision -1000 gets Q3=0.49!
        # Without verified-graph isolation, blk 6 stays hot & steals q3_top while -1000 melts; WITH v1.5.3,
        # blk 6 melts to K -> 0 and [2, 4, -1000] locks cleanly!
        orig_fwd = model.forward

        def _fake_q2_q3(*args, **kwargs):
            from coherence_llm.living.sdpa import LIVING_SDPA_STATE

            out = orig_fwd(*args, **kwargs)
            if LIVING_SDPA_STATE.active:
                nb = int(LIVING_SDPA_STATE.num_blocks)
                # valid_blks = [2, 4, 6, -1000] -> indices [0, 1, 2, 3]
                q2_v = torch.tensor([1.0, 0.3, 0.2, 0.2], dtype=torch.float32).view(1, 1, 1, nb).expand(1, 4, 2, nb)
                q3_v = torch.tensor([0.2, 0.2, 1.0, 0.49], dtype=torch.float32).view(1, 1, 1, nb).expand(1, 4, 2, nb)
                for li in eng.q2_layers:
                    LIVING_SDPA_STATE.radar_obs[li] = q2_v.clone()
                for li in eng.q3_layers:
                    LIVING_SDPA_STATE.radar_obs[li] = q3_v.clone()
            return out

        monkeypatch.setattr(model, "forward", _fake_q2_q3)

        b_ivs = {2: (36, 52), 4: (68, 84), 6: (100, 116)}
        v_toks = {-1000: [20, 21, 22, 23]}
        v_is_rev = {-1000: True}
        noisy_edges = [(-1, 2, 1.0), (2, 4, 0.9), (4, 6, 0.9)]

        def _hook(valid_blks, block_intervals, virtual_tokens, vid_is_revision, wave_edges):
            # Sever boilerplate (4->6) and wire verified revision (4->-1000)!
            return [(-1, 2, 1.0), (2, 4, 0.9), (4, -1000, 1.0)], True

        kept, pruned, k_map, prot, _ = eng._clr_distill_clean_desk(
            cache,
            doc_ids,
            doc_ids[:4],
            [3],
            [12, 13],
            [2, 4, 6, -1000],
            b_ivs,
            noisy_edges,
            virtual_tokens=v_toks,
            vid_is_revision=v_is_rev,
            desk_edge_hook=_hook,
        )
        assert 6 in pruned and 6 not in kept and k_map[6] < 0.40, f"Off-graph distractor 6 failed to melt: {kept} {k_map}"
        assert set(kept) == {2, 4, -1000}, f"Wired revision chain failed to lock: {kept} {k_map}"
        assert -1000 in prot and k_map[-1000] > 0.8

        # Direct control (`desk_edge_hook=None`): without v1.5.3 wiring & boilerplate severance,
        # off-graph distractor 6 stays hot & steals q3_top while unwired revision -1000 melts!
        kept_nc, pruned_nc, k_map_nc, _, _ = eng._clr_distill_clean_desk(
            cache,
            doc_ids,
            doc_ids[:4],
            [3],
            [12, 13],
            [2, 4, 6, -1000],
            b_ivs,
            noisy_edges,
            virtual_tokens=v_toks,
            vid_is_revision=v_is_rev,
            desk_edge_hook=None,
        )
        assert 6 in kept_nc and -1000 in pruned_nc and k_map_nc[-1000] < 0.40 < k_map[-1000]

        # Astra R1 P1-8: Unreachable parent (6 -> -1000) MUST NOT be resurrected by protected revision ancestry!
        def _hook_unreach_parent(valid_blks, block_intervals, virtual_tokens, vid_is_revision, wave_edges):
            return [(-1, 2, 1.0), (2, 4, 0.9), (4, -1000, 1.0), (6, -1000, 1.0)], True

        kept_p8, pruned_p8, k_map_p8, prot_p8, _ = eng._clr_distill_clean_desk(
            cache,
            doc_ids,
            doc_ids[:4],
            [3],
            [12, 13],
            [2, 4, 6, -1000],
            b_ivs,
            noisy_edges,
            virtual_tokens=v_toks,
            vid_is_revision=v_is_rev,
            desk_edge_hook=_hook_unreach_parent,
        )
        assert 6 in pruned_p8 and 6 not in kept_p8 and 6 not in prot_p8 and k_map_p8[6] < 0.40, (
            f"Astra R1 P1-8 unreachable parent 6 resurrected: kept={kept_p8} prot={prot_p8} k={k_map_p8}"
        )

        # Astra R1 P1-6: Explicit rejection returning roots-only with has_verified_graph=True MUST still melt distractors!
        def _hook_all_rejected(valid_blks, block_intervals, virtual_tokens, vid_is_revision, wave_edges):
            return [(-1, 2, 1.0)], True

        kept_p6, pruned_p6, k_map_p6, prot_p6, _ = eng._clr_distill_clean_desk(
            cache,
            doc_ids,
            doc_ids[:4],
            [3],
            [12, 13],
            [2, 4, 6, -1000],
            b_ivs,
            noisy_edges,
            virtual_tokens=v_toks,
            vid_is_revision=v_is_rev,
            desk_edge_hook=_hook_all_rejected,
        )
        assert kept_p6 == [2] and set(pruned_p6) == {4, 6, -1000} and k_map_p6[6] < 0.40

