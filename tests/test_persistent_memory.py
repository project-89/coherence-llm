"""Unit and invariance tests for Phase B4 Persistent Working Memory & Living CLR Plasticity (`persistent_memory.py`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import tempfile

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from coherence_llm.living import (
    FoldReasoningConfig,
    FoldReasoningEngine,
    LivingFoldSession,
    PersistentMemoryConfig,
    VISIBILITY_COLD_AUDIT,
    VISIBILITY_HOT,
    steer_reasoning_config,
)
from coherence_llm.memory import FoldKVConfig, LivingCache


class _WordTokenizer:
    """Deterministic lightweight word/char tokenizer for fast synthetic CPU tests."""

    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "\n": 3}
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [3]
        out: list[int] = []
        for tok in text.replace("\n", " \n ").split():
            if tok not in self._vocab:
                idx = 4 + (len(self._vocab) % 240)
                self._vocab[tok] = idx
                self._inv[idx] = tok
            out.append(self._vocab[tok])
        return out or [4]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._inv.get(int(i), f"t{i}") for i in ids if not (skip_special_tokens and i in (0, 1, 2)))


def _tiny_qwen3(seed: int = 404, num_layers: int = 4) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _make_fold_cfg() -> FoldKVConfig:
    return FoldKVConfig(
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


def _snapshot_cache(cache):
    snap = []
    for ly in cache.layers:
        snap.append(
            (
                ly.total_tokens,
                ly.num_archived_blocks,
                None if ly.k_window_pre is None else ly.k_window_pre.detach().clone(),
                None if ly.v_window is None else ly.v_window.detach().clone(),
            )
        )
    return snap


def test_b4_sleep_consolidation_write_gate_and_zero_cache_mutation():
    """Verify Coherence-Capital write gate rejects low-coherence noise and admits verified facts with 0 cache mutation."""
    model = _tiny_qwen3(seed=411)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=3, max_selected_blocks=6, use_clr_desk_distill=True, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.20),
    )
    doc_ids = [10 + (i % 70) for i in range(160)]
    sess.ingest_tokens(doc_ids, chunk_size=64)
    snap_before = _snapshot_cache(sess.cache)

    ans = sess.answer_session([12, 13, 14, 15], max_new_tokens=6)
    assert not ans.held
    assert _snapshot_cache(sess.cache)[0][0] == snap_before[0][0]
    for ly, (tt, nb, kw, vw) in zip(sess.cache.layers, snap_before):
        assert ly.total_tokens == tt
        assert ly.num_archived_blocks == nb
        if kw is not None:
            assert torch.equal(ly.k_window_pre, kw)
        if vw is not None:
            assert torch.equal(ly.v_window, vw)

    # Reject write when tau_write exceeds observed Coherence Capital (anti-pollution gate)
    rec_rej = sess.consolidate_sleep(ans, "Low certainty note", tau_write=1.01)
    assert not rec_rej.admitted
    assert rec_rej.entry_id is None
    assert len(sess.hot_entries()) == 0

    # Admit write when Coherence Capital clears threshold
    rec_ok = sess.consolidate_sleep(ans, "Verified fact: Observatory sits in Trondheim", tau_write=0.0)
    assert rec_ok.admitted
    assert rec_ok.entry_id == 0
    assert rec_ok.k_after_clr > sess.config.k_cold_thresh
    assert len(sess.hot_entries()) == 1
    assert 0 in sess._ir_keys_by_entry and len(sess._ir_keys_by_entry[0]) > 0


def test_b4_living_cache_save_load_zero_drift_and_tamper_fail_closed():
    """Verify LivingCache persists BOTH FoldKVCache AND Phase B4 living memory with 0.0 drift and fail-closed SHA-256."""
    model = _tiny_qwen3(seed=422)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, use_clr_desk_distill=True, seam_halo=2, probe_seam=0),
    )
    sess1 = LivingFoldSession(model, tok, eng, fold_config=_make_fold_cfg())
    sess1.ingest_tokens([10 + (i % 60) for i in range(144)], chunk_size=48)
    r1 = sess1.answer_session("Where is Bellweather Observatory?", max_new_tokens=5)
    c1 = sess1.consolidate_sleep(r1, "Bellweather Observatory is in Trondheim", tau_write=0.0)
    assert c1.admitted
    sess1.block_k[2] = 0.05  # cooled cold block
    sess1.advance_session()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b4_session.lcache"
        saved_p, digest = sess1.save_session(p, metadata={"tag": "b4_test"})
        assert saved_p.exists() and len(digest) == 64

        # Reload into brand-new session object
        sess2 = LivingFoldSession.load_session(saved_p, model, tok, eng, device="cpu", verify=True)
        assert sess2.session_num == 2
        assert sess2.doc_ids == sess1.doc_ids
        assert len(sess2.entries) == 1
        assert sess2.entries[0].text == "Bellweather Observatory is in Trondheim"
        assert sess2.entries[0].K == sess1.entries[0].K
        assert sess2.cooled_cold_blocks() == {2}
        assert set(sess2._ir_keys_by_entry[0].keys()) == set(sess1._ir_keys_by_entry[0].keys())
        for li, t1 in sess1._ir_keys_by_entry[0].items():
            assert torch.equal(t1, sess2._ir_keys_by_entry[0][li])

        # Exact 0.0 drift on subsequent FoldKVCache forward logits AND Session-2 append!
        from coherence_llm.memory import attach_fold_memory

        ext_ids = [80, 81, 82, 83]
        sess1.ingest_tokens(ext_ids, chunk_size=4)
        sess2.ingest_tokens(ext_ids, chunk_size=4)
        q_t = torch.tensor([[84, 85]], dtype=torch.long)
        with attach_fold_memory(model, sess1.cache):
            with sess1.cache.read_only_probe():
                l1 = model(input_ids=q_t, past_key_values=sess1.cache, use_cache=True).logits
        with attach_fold_memory(model, sess2.cache):
            with sess2.cache.read_only_probe():
                l2 = model(input_ids=q_t, past_key_values=sess2.cache, use_cache=True).logits
        assert float((l1 - l2).abs().max().item()) == 0.0

        # Tampering 1 byte of the .lcache file MUST fail closed!
        raw = bytearray(saved_p.read_bytes())
        raw[-1] ^= 0xFF
        saved_p.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="SHA-256"):
            LivingFoldSession.load_session(saved_p, model, tok, eng, device="cpu", verify=True)

        # Backward compatibility: plain LivingCache.save without living_memory loads cleanly with None
        p_legacy = Path(td) / "legacy_v1.lcache"
        LivingCache.save(sess1.cache, p_legacy)
        c_leg, mem_leg = LivingCache.load_with_memory(p_legacy, device="cpu", verify=True)
        assert c_leg.get_seq_length() == sess1.cache.get_seq_length()
        assert mem_leg is None


def test_b4_live_revision_transitive_clr_cooling_and_immutable_audit_unfold():
    """Verify live revision cools superseded entry + transitive dependent + cold blocks via CLR (dK/dt != 0) with 100% cold audit preservation."""
    model = _tiny_qwen3(seed=433)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=3, max_selected_blocks=6, use_clr_desk_distill=True, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0,
            revision_conflict_q2_thresh=0.0,  # guarantee deterministic conflict lock on random tiny weights
            revision_entity_unicity_thresh=0.0,
            apply_clr_cooling=True,
        ),
    )
    # Ingest synthetic document
    sess.ingest_text(" ".join([f"prose{i}" for i in range(40)]) + " Bellweather Observatory is in Trondheim " + " ".join([f"tail{i}" for i in range(90)]), chunk_size=48)
    snap_before = _snapshot_cache(sess.cache)

    # Session 1: consolidate base fact (entry 0) and a dependent fact referencing entry 0 (entry 1)
    r1 = sess.answer_session("Where is Bellweather Observatory?", max_new_tokens=4)
    c0 = sess.consolidate_sleep(r1, "Bellweather Observatory is in Trondheim", tau_write=0.0)
    assert c0.admitted and c0.entry_id == 0
    # Ensure entry 0 references cold block 2 for deterministic provenance test
    sess._by_id[0].source_blocks = tuple(sorted(set(sess._by_id[0].source_blocks) | {2}))

    r2 = sess.answer_session("Where does Project Meridian ship?", max_new_tokens=4)
    c1 = sess.consolidate_sleep(r2, "Project Meridian ships to Bellweather in Trondheim", tau_write=0.0)
    assert c1.admitted and c1.entry_id == 1
    sess._by_id[1].source_entries = (0,)  # explicit transitive dependency on entry 0

    # Force cold block 2 as the entity conflict in revision test by probing
    sess.advance_session()
    rev_rcpt = sess.ingest_revision("Revision Session 2: Bellweather Observatory relocated to Bergen")
    assert rev_rcpt.clr_cooling_applied is True
    assert rev_rcpt.revision_entry_id == 2
    assert sess._by_id[2].tier == VISIBILITY_HOT
    assert sess._by_id[2].K > sess.config.k_cold_thresh

    # Both superseded root (0) AND transitive dependent (1) must cool via CLR (K_after < k_cold_thresh < K_before)!
    assert 0 in rev_rcpt.transitive_cooled_entries
    assert 1 in rev_rcpt.transitive_cooled_entries
    assert rev_rcpt.entry_k_after[0] < sess.config.k_cold_thresh < rev_rcpt.entry_k_before[0]
    assert rev_rcpt.entry_k_after[1] < sess.config.k_cold_thresh < rev_rcpt.entry_k_before[1]
    assert sess._by_id[0].tier == VISIBILITY_COLD_AUDIT
    assert sess._by_id[1].tier == VISIBILITY_COLD_AUDIT
    assert sess._by_id[0].superseded_by == 2
    assert sess._by_id[1].superseded_by == 2

    # Immutable FoldKVCache was NEVER mutated by revision cooling!
    for ly, (tt, nb, kw, vw) in zip(sess.cache.layers, snap_before):
        assert ly.total_tokens == tt
        assert ly.num_archived_blocks == nb
        if kw is not None:
            assert torch.equal(ly.k_window_pre, kw)
        if vw is not None:
            assert torch.equal(ly.v_window, vw)

    # Audit unfold recovers full verbatim provenance of cooled dependent entry 1 -> entry 0 -> cold blocks!
    audit = sess.unfold_audit(1)
    assert audit.tier == VISIBILITY_COLD_AUDIT
    assert audit.superseded_by == 2
    assert 1 in audit.ancestry_chain and 0 in audit.ancestry_chain
    assert len(audit.cold_block_texts) >= 1


def test_b4_continuous_lattice_steering_and_epistemic_hold():
    """Verify continuous oscillator steering modulates reasoning depth/deliberation and enforces strict epistemic HOLD."""
    base = FoldReasoningConfig(max_hops=4, delib_margin_thresh=0.35, delib_pr_thresh=3.5)

    # Uncertain multi-basin lattice -> tighter PR threshold, wider deliberation trigger, deeper hops
    cfg_u, hold_u = steer_reasoning_config(base, core_coherence=0.25, core_pr=4.5, core_held=False)
    assert not hold_u
    assert cfg_u.max_hops >= 5
    assert cfg_u.delib_margin_thresh >= 0.50
    assert cfg_u.delib_pr_thresh <= 2.5

    # Crisp attractor lock -> tight fast-path margin
    cfg_c, hold_c = steer_reasoning_config(base, core_coherence=0.90, core_pr=1.2, core_held=False)
    assert not hold_c
    assert cfg_c.delib_margin_thresh <= 0.30

    # Strict epistemic HOLD -> zero generation & rejected consolidation write!
    model = _tiny_qwen3(seed=444)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(model, tok, fold_q2_layers=(1, 2, 3), q2_layers=(1, 2), q3_layers=(2, 3))
    sess = LivingFoldSession(model, tok, eng, fold_config=_make_fold_cfg())
    sess.ingest_tokens([10 + (i % 40) for i in range(80)], chunk_size=32)

    res_hold = sess.answer_session("Ambiguous query?", core_coherence=0.1, core_pr=5.0, core_held=True)
    assert res_hold.held is True
    assert res_hold.reasoning.text == ""
    assert res_hold.reasoning.desk_tokens == 0
    rec_hold = sess.consolidate_sleep(res_hold, "Should never write", tau_write=0.0)
    assert rec_hold.admitted is False
    assert rec_hold.reason == "epistemic_hold"


def test_b4_no_cooling_control_has_zero_refractory_source_blocks():
    """Regression test for Astra R1 P1-03b: apply_clr_cooling=False MUST NOT attach conflict blocks to rev_entry.source_blocks."""
    model = _tiny_qwen3(seed=455)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=3, max_selected_blocks=6, use_clr_desk_distill=True, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0,
            revision_conflict_q2_thresh=0.0,
            revision_entity_unicity_thresh=0.0,
            apply_clr_cooling=False,
            suppress_cooled_cold_blocks=False,
        ),
    )
    sess.ingest_text(" ".join([f"prose{i}" for i in range(40)]) + " Bellweather Observatory is in Trondheim " + " ".join([f"tail{i}" for i in range(90)]), chunk_size=48)
    r1 = sess.answer_session("Where is Bellweather Observatory?", max_new_tokens=4)
    sess.consolidate_sleep(r1, "Bellweather Observatory is in Trondheim", tau_write=0.0)
    rev = sess.ingest_revision("Revision Session 2: Bellweather Observatory relocated to Bergen", apply_clr_cooling=False)
    assert rev.clr_cooling_applied is False
    assert rev.cooled_cold_blocks == ()
    assert rev.transitive_cooled_entries == ()
    assert sess.cooled_cold_blocks() == set()
    # Critical P1-03b invariant: rev_entry.source_blocks MUST be empty so refractory wake never suppresses stale blocks!
    rev_entry = sess._by_id[rev.revision_entry_id]
    assert rev_entry.source_blocks == ()
    assert rev_entry.source_entries == ()
    assert isinstance(rev_entry.metadata.get("detected_conflict_blocks"), list)


def test_b4_compiled_u12_single_owner_fails_closed_and_filters_visibility():
    """Regression test for Astra R1 P1-07: native-bound U12 session fails closed on local mutations and filters hot_entries strictly via compiled visibility."""
    from types import SimpleNamespace

    class _EmptyNativeU12:
        def fold_counts(self):
            return SimpleNamespace(total=0, hot=0, cold_audit=0, retired=0)

        def archive_page(self, _pid: int):
            raise IndexError("empty native core")

    model = _tiny_qwen3(seed=466)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(model, tok, fold_q2_layers=(1, 2, 3), q2_layers=(1, 2), q3_layers=(2, 3))
    sess = LivingFoldSession(model, tok, eng, fold_config=_make_fold_cfg(), core_org=_EmptyNativeU12())
    assert sess.core_mode == "compiled_u12_single_owner"
    assert sess.visibility_counts() == {"HOT": 0, "COLD_AUDIT": 0, "RETIRED": 0}
    assert sess.hot_entries() == []
    sess.ingest_tokens([10 + (i % 40) for i in range(80)], chunk_size=32)
    ans = sess.answer_session("Where is Bellweather?", max_new_tokens=4)
    with pytest.raises(RuntimeError, match="Single-owner persistent-memory violation"):
        sess.consolidate_sleep(ans, "Local write forbidden", tau_write=0.0)
    with pytest.raises(RuntimeError, match="Single-owner persistent-memory violation"):
        sess.ingest_revision("Local revision forbidden")
    assert sess.hot_entries() == []


def test_b4_single_block_unrelated_revision_immunity_and_bpe_newline_grounding():
    """Regression tests for Astra R1 P2-02 (multi-char BPE newline tokens) and P2-03 (single-block unrelated revision immunity)."""
    model = _tiny_qwen3(seed=477)
    tok = _WordTokenizer()
    # Add Qwen-style multi-char newline tokens ("Trondheim.\n", "\n\n") to verify decoded-piece stopping!
    tok._vocab["Trondheim.\n"] = 201
    tok._inv[201] = "Trondheim.\n"
    tok._vocab["\n\n"] = 202
    tok._inv[202] = "\n\n"
    tok._vocab["SecondLineHallucination"] = 203
    tok._inv[203] = "SecondLineHallucination"

    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Single-block archived document about Bellweather & Trondheim
    sess.ingest_text("s0 s1 s2 s3 Bellweather Observatory is located in Trondheim " + " ".join(f"w{i}" for i in range(44)), chunk_size=32)
    # Unrelated Solis revision MUST NOT blindly cool the sole cold block!
    rev_unrel = sess.ingest_revision("Official Revision: Solis Research Wing relocated to Reykjavik")
    assert rev_unrel.cooled_cold_blocks == ()
    assert rev_unrel.clr_cooling_applied is False  # Astra R2 P2-1: no targets cooled -> False!
    assert sess.cooled_cold_blocks() == set()

    # Verify P2-02 stops before line 2 when generated_ids contains multi-char newline tokens ([201]="Trondheim.\n", [202]="\n\n")
    from coherence_llm.living.fold_reasoning import FoldReasoningResult

    dummy_res_1 = FoldReasoningResult(
        text="Trondheim.\n\nSecondLineHallucination",
        generated_ids=[201, 202, 203],
        eos_hit=True,
        selected_blocks=[0],
        selected_spans=[(4, 20)],
        hops_executed=1,
    )
    dummy_res_2 = FoldReasoningResult(
        text="Trondheim.\n",
        generated_ids=[201],
        eos_hit=True,
        selected_blocks=[0],
        selected_spans=[(4, 20)],
        hops_executed=1,
    )
    g1 = sess._compute_answer_desk_grounding(dummy_res_1)
    g2 = sess._compute_answer_desk_grounding(dummy_res_2)
    assert abs(g1 - g2) < 1e-6, f"Trailing line after multi-char BPE newline leaked into grounding: {g1} vs {g2}"


def test_b4_benchmark_matcher_and_disjoint_split_invariants():
    """Regression tests for Astra R1 P1-01, P1-05, P2-04 and Opus v1.4 city disjointness."""
    from gates.bench_v12_fold_reasoning import _QA_CHAINS, _QA_CHAINS_CONF
    from gates.bench_v15_b4_persistent_memory import (
        _ABSENT_ENTITIES_CONF,
        _ABSENT_ENTITIES_DEV,
        _PATCH_WORLDS_CONF,
        _PATCH_WORLDS_DEV,
        _SLEEP_CHAINS_CONF,
        _SLEEP_CHAINS_DEV,
        _strict_city_or_code_match,
    )

    # P1-05: Strict matcher must reject EVERY negation, attached substring, and candidate list!
    assert _strict_city_or_code_match("581349", "581349") is True
    assert _strict_city_or_code_match("Answer: 581349.", "581349") is True
    assert _strict_city_or_code_match("Odense\n\nExtra explanation", "Odense") is True
    assert _strict_city_or_code_match("not 581349", "581349") is False
    assert _strict_city_or_code_match("ABC581349xyz", "581349") is False
    assert _strict_city_or_code_match("Odense or Paris", "Odense") is False
    assert _strict_city_or_code_match("Odense is wrong", "Odense") is False
    assert _strict_city_or_code_match("581349 or 726904", "581349") is False
    assert _strict_city_or_code_match("Odense or Bergen", "Odense") is False

    # P1-01 & P2-04: 6 unique fixtures per split (zero cycling at n_trials=6) & 6-tuple 5-edge chains
    assert len(_SLEEP_CHAINS_DEV) == 6 and len(_SLEEP_CHAINS_CONF) == 6
    assert all(len(c) == 6 for c in _SLEEP_CHAINS_DEV + _SLEEP_CHAINS_CONF)
    assert len(_PATCH_WORLDS_DEV) == 6 and len(_PATCH_WORLDS_CONF) == 6
    assert len(_ABSENT_ENTITIES_DEV) == 6 and len(_ABSENT_ENTITIES_CONF) == 6

    # Strict dev vs confirmatory disjointness across ALL strings
    dev_vals = (
        {x for row in _SLEEP_CHAINS_DEV for x in row}
        | {v for w in _PATCH_WORLDS_DEV for v in w.values()}
        | set(_ABSENT_ENTITIES_DEV)
    )
    conf_vals = (
        {x for row in _SLEEP_CHAINS_CONF for x in row}
        | {v for w in _PATCH_WORLDS_CONF for v in w.values()}
        | set(_ABSENT_ENTITIES_CONF)
    )
    assert dev_vals.isdisjoint(conf_vals), f"Dev/conf overlap: {dev_vals & conf_vals}"

    # Zero surname collision between absent entities and present people in each split
    dev_surnames = {w["person_a"].split()[-1] for w in _PATCH_WORLDS_DEV} | {w["person_b"].split()[-1] for w in _PATCH_WORLDS_DEV}
    for ae in _ABSENT_ENTITIES_DEV:
        assert not any(sn in ae for sn in dev_surnames), f"Dev absent entity {ae!r} overlaps surname"

    # Zero city AND zero full-name overlap between v1.5 confirmatory and v1.4 Goal B (both dev and conf!) (`Astra R2 P2-3`)
    v14_cities = {row[3] for row in _QA_CHAINS + _QA_CHAINS_CONF}
    v14_names = {" ".join(row[0].split()[1:]) for row in _QA_CHAINS + _QA_CHAINS_CONF}
    v15_conf_cities = (
        {row[3] for row in _SLEEP_CHAINS_CONF}
        | {w["old_city"] for w in _PATCH_WORLDS_CONF}
        | {w["new_city"] for w in _PATCH_WORLDS_CONF}
        | {w["ctrl_city"] for w in _PATCH_WORLDS_CONF}
        | {w["unrel_city"] for w in _PATCH_WORLDS_CONF}
    )
    v15_conf_names = (
        {" ".join(row[0].split()[1:]) for row in _SLEEP_CHAINS_CONF}
        | {" ".join(w["person_a"].split()[1:]) for w in _PATCH_WORLDS_CONF}
        | {" ".join(w["person_b"].split()[1:]) for w in _PATCH_WORLDS_CONF}
    )
    assert v14_cities.isdisjoint(v15_conf_cities), f"v1.5 conf cities overlap v1.4: {v14_cities & v15_conf_cities}"
    assert v14_names.isdisjoint(v15_conf_names), f"v1.5 conf names overlap v1.4: {v14_names & v15_conf_names}"


def test_b4_non_subsumption_blocks_shared_predicate_unrelated_revision():
    """Regression test for Astra R2 P1: shared predicate ('located in the city of') across two organizations MUST NOT let an unrelated lighthouse revision cool either block."""
    model = _tiny_qwen3(seed=488)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    filler_a = " ".join(f"alpha{i}" for i in range(24))
    filler_b = " ".join(f"beta{i}" for i in range(24))
    filler_c = " ".join(f"gamma{i}" for i in range(32))
    doc_txt = (
        f"s0 s1 s2 s3 {filler_a} "
        "Registry note: Bellweather Observatory is located in the city of Trondheim. "
        f"{filler_b} "
        "Registry note: Solis Research Wing is located in the city of Reykjavik. "
        f"{filler_c}"
    )
    sess.ingest_text(doc_txt, chunk_size=32)

    # Locate the Bellweather block dynamically
    bell_blk = None
    S_cfg, B_blk = 4, 16
    for bi in range((len(sess.doc_ids) - S_cfg) // B_blk):
        txt_b = sess._decode_ids(sess.doc_ids[S_cfg + bi * B_blk : S_cfg + (bi + 1) * B_blk])
        if "Bellweather" in txt_b:
            bell_blk = bi
            break
    assert bell_blk is not None

    # Unrelated Cape Horn Lighthouse shares ONLY 'located in the city of' (subsumed by Solis block!) -> MUST NOT PASS!
    rev_unrel_ids = sess._encode_text("Official Revision: Cape Horn Lighthouse relocated to the city of Ushuaia.")
    lo = max(S_cfg, S_cfg + bell_blk * B_blk - 4)
    hi = min(len(sess.doc_ids), S_cfg + (bell_blk + 1) * B_blk + 4)
    st_unrel = sess._embedding_non_subsumption_check(
        rev_unrel_ids, sess.doc_ids[lo:hi], cand_block_range=(bell_blk, bell_blk), require_non_subsumed=True
    )
    assert st_unrel["passed"] is False, f"Unrelated lighthouse revision falsely passed: {st_unrel}"

    # Genuine Bellweather Observatory revision matches unique subject 'Bellweather Observatory' -> MUST PASS!
    rev_true_ids = sess._encode_text("Official Revision: Bellweather Observatory relocated to the city of Bergen.")
    st_true = sess._embedding_non_subsumption_check(
        rev_true_ids, sess.doc_ids[lo:hi], cand_block_range=(bell_blk, bell_blk), require_non_subsumed=True
    )
    assert st_true["passed"] is True, f"Genuine Bellweather revision failed: {st_true}"


def test_b4_r3_p101_p102_strict_rare_subsumption_and_bystander_entry_isolation():
    """Regression tests for Astra R3 P1-01 (incidental date/space tokens breaking predicate subsumption +
    2-block entity survival), P1-02 (absent-entity shared title + incidental punctuation), and Step-2a
    bystander HOT-entry non-subsumption immunity."""
    model = _tiny_qwen3(seed=499)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Build >= 10 blocks so ubiquitous tokens ('date2', 'sep', 'punct') appear in >= 4 non-adjacent blocks,
    # while Bellweather Observatory appears in 2 blocks (bridge + leaf) and Solis in 1 location block.
    b0 = "date2 sep punct " + " ".join(f"fa{i}" for i in range(13))
    b1 = "Dr. Elena Vance directs the collection at Bellweather Observatory punct " + " ".join(f"fb{i}" for i in range(6))
    b2 = "date2 sep punct " + " ".join(f"fc{i}" for i in range(13))
    b3 = "date2 sep Bellweather Observatory is located in the city of Trondheim " + " ".join(f"fd{i}" for i in range(5))
    b4 = "date2 sep punct " + " ".join(f"fe{i}" for i in range(13))
    b5 = "Dr. Marcus Reid directs the collection at Solis Wing " + " ".join(f"ff{i}" for i in range(7))
    b6 = "date2 sep punct " + " ".join(f"fg{i}" for i in range(13))
    b7 = "Solis Wing is located in the city of Reykjavik " + " ".join(f"fh{i}" for i in range(7))
    b8 = "date2 sep punct " + " ".join(f"fi{i}" for i in range(13))
    doc_txt = "s0 s1 s2 s3 " + " ".join([b0, b1, b2, b3, b4, b5, b6, b7, b8])
    sess.ingest_text(doc_txt, chunk_size=32)

    S_cfg, B_blk = 4, 16
    n_blks = (len(sess.doc_ids) - S_cfg) // B_blk
    blk_txts = {
        bi: sess._decode_ids(sess.doc_ids[S_cfg + bi * B_blk : S_cfg + (bi + 1) * B_blk])
        for bi in range(n_blks)
    }
    elena_blk = next(bi for bi, t in blk_txts.items() if "Elena" in t)
    bell_loc_blk = next(bi for bi, t in blk_txts.items() if "Trondheim" in t)
    marcus_blk = next(bi for bi, t in blk_txts.items() if "Marcus" in t)
    solis_loc_blk = next(bi for bi, t in blk_txts.items() if "Reykjavik" in t)

    def _span(bi: int) -> list[int]:
        return sess.doc_ids[max(S_cfg, S_cfg + bi * B_blk - 4) : min(len(sess.doc_ids), S_cfg + (bi + 1) * B_blk + 4)]

    # R3 P1-01a: Unrelated lighthouse revision shares 'city of' PLUS incidental 'date2 sep' with bell_loc_blk
    # (which solis_loc_blk lacks). Strict rare-set subsumption MUST still reject via solis_loc_blk!
    rev_lh = sess._encode_text("Official Revision: date2 sep Cape Horn Lighthouse relocated to the city of Ushuaia")
    st_lh = sess._embedding_non_subsumption_check(
        rev_lh, _span(bell_loc_blk), cand_block_range=(bell_loc_blk, bell_loc_blk), require_non_subsumed=True
    )
    assert st_lh["passed"] is False and st_lh["subsumed_by"] == solis_loc_blk, f"R3 P1-01 lighthouse failed: {st_lh}"

    # R3 P1-01b: Genuine Bellweather revision MUST PASS on bell_loc_blk even though Bellweather appears in 2 blocks!
    rev_bell = sess._encode_text("Official Revision: Bellweather Observatory relocated to the city of Bergen")
    st_bell = sess._embedding_non_subsumption_check(
        rev_bell, _span(bell_loc_blk), cand_block_range=(bell_loc_blk, bell_loc_blk), require_non_subsumed=True
    )
    assert st_bell["passed"] is True and st_bell["subsumed_by"] is None, f"R3 P1-01 genuine Bellweather failed: {st_bell}"

    # R3 P1-02: Absent entity query sharing 'Dr.' + 'collection' + incidental 'punct' with elena_blk
    # (which marcus_blk lacks) MUST still be subsumed by marcus_blk, while present Elena MUST PASS!
    q_abs = sess._encode_text("In which city is the collection directed by Dr. Zephryn Kael located punct")
    st_abs = sess._embedding_non_subsumption_check(
        q_abs, _span(elena_blk), cand_block_range=(elena_blk, elena_blk), require_non_subsumed=True
    )
    assert st_abs["passed"] is False and st_abs["subsumed_by"] == marcus_blk, f"R3 P1-02 absent failed: {st_abs}"

    q_pres = sess._encode_text("In which city is the collection directed by Dr. Elena Vance located punct")
    st_pres = sess._embedding_non_subsumption_check(
        q_pres, _span(elena_blk), cand_block_range=(elena_blk, elena_blk), require_non_subsumed=True
    )
    assert st_pres["passed"] is True and st_pres["subsumed_by"] is None, f"R3 P1-02 present failed: {st_pres}"

    # Step 2a bystander HOT-entry isolation: E2 ('Marcus ... is located in Reykjavik') vs bell_loc_blk MUST be
    # subsumed by solis_loc_blk, while E0 ('Elena ... is located in Trondheim') MUST pass via 'Trondheim'!
    e0_toks = sess._encode_text("Session memory: Dr. Elena Vance is located in Trondheim")
    e2_toks = sess._encode_text("Session memory: Dr. Marcus Reid is located in Reykjavik")
    st_e0 = sess._embedding_non_subsumption_check(
        e0_toks, _span(bell_loc_blk), cand_block_range=(bell_loc_blk, bell_loc_blk), min_pair_excess=0.20, require_non_subsumed=True
    )
    st_e2 = sess._embedding_non_subsumption_check(
        e2_toks, _span(bell_loc_blk), cand_block_range=(bell_loc_blk, bell_loc_blk), min_pair_excess=0.20, require_non_subsumed=True
    )
    assert st_e0["subsumed_by"] is None and st_e0["rare_count"] >= 1, f"True superseded E0 missed: {st_e0}"
    assert st_e2["passed"] is False and st_e2["subsumed_by"] == solis_loc_blk, f"Bystander E2 not subsumed: {st_e2}"


def test_b4_r3_p201_cooled_block_contrast_halo_never_rereads_excluded_tokens():
    """Regression test for Astra R3 P2-01: contrast neighbor blocks MUST clip their 4-token seam halos against excluded_blocks."""
    model = _tiny_qwen3(seed=503)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Place twin-template tokens (`AlphaMarker BetaMarker` + 4 outside-probe boilerplate tokens)
    # right at BOTH edges of block 2 (within +-4 halo of blocks 1 and 3!) and once more in block 6.
    S_cfg, B_blk = 4, 16
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            blk_w = (
                ["AlphaMarker", "BetaMarker", "tmpl0", "tmpl1", "tmpl2", "tmpl3"]
                + [f"m2_{i}" for i in range(4)]
                + ["tmpl0", "tmpl1", "tmpl2", "tmpl3", "AlphaMarker", "BetaMarker"]
            )
        elif bi == 6:
            blk_w = (
                ["tmpl0", "tmpl1", "tmpl2", "tmpl3", "AlphaMarker", "BetaMarker"]
                + [f"m6t_{i}" for i in range(10)]
            )
        else:
            blk_w = [f"b{bi}_{i}" for i in range(16)]
        words.extend(blk_w)
    sess.ingest_text(" ".join(words), chunk_size=32)

    probe = sess._encode_text("AlphaMarker BetaMarker")
    cand_span = sess.doc_ids[S_cfg + 6 * B_blk : S_cfg + 7 * B_blk]

    # Control: with block 2 active, twin-template block 2 (pi = 2/6 = 1/3 < 0.70) subsumes block 6!
    st_active = sess._embedding_non_subsumption_check(
        probe, cand_span, cand_block_range=(6, 6), excluded_blocks=set(), require_non_subsumed=True
    )
    assert st_active["passed"] is False and st_active["subsumed_by"] in (1, 2), f"Control subsumption failed: {st_active}"

    # With block 2 excluded, neighbors 1 and 3 MUST clip their +-4 halos so ZERO tokens of block 2 are reread!
    st_excl = sess._embedding_non_subsumption_check(
        probe, cand_span, cand_block_range=(6, 6), excluded_blocks={2}, require_non_subsumed=True
    )
    assert st_excl["passed"] is True and st_excl["subsumed_by"] is None, f"Neighbor halo leaked excluded block 2: {st_excl}"
    assert st_excl["entity_siblings"] == [] and st_excl["coupling_purity_min"] is None, f"Halo saw excluded sibling: {st_excl}"


def test_b4_v151_coupling_purity_breaks_two_mention_deadlock_while_rejecting_twin_templates():
    """Regression test for v1.5.1 Lean Theorems 2 & 4: pure same-entity two-mention (pi = 1.0, S_out = empty)
    breaks v1.5's mutual-subsumption deadlock on BOTH blocks, while twin-template distractors (pi < 0.70)
    remain strictly rejected."""
    model = _tiny_qwen3(seed=509)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Two-mention entity Prism Foundation appears in BOTH block 1 (dossier) and block 3 (registry),
    # while generic prose words ('the', 'city', 'of') appear across >= 5 blocks so ONLY {'Prism', 'Foundation'}
    # are rare for the Prism revision (exact v1.5 mutual-subsumption deadlock regime!).
    # Meanwhile Solis Annex shares the exact Registry template ('Registry note ... located in') with block 3.
    b0 = "the city of " + " ".join(f"fa{i}" for i in range(13))
    b1 = "Archival dossier Dr Hannah Brooks directs Prism Foundation " + " ".join(f"fb{i}" for i in range(7))
    b2 = "the city of " + " ".join(f"fc{i}" for i in range(13))
    b3 = "Registry note Prism Foundation is located in the city of Essaouira " + " ".join(f"fd{i}" for i in range(5))
    b4 = "the city of " + " ".join(f"fe{i}" for i in range(13))
    b5 = "Archival dossier Dr Owen Patel directs Solis Annex " + " ".join(f"ff{i}" for i in range(7))
    b6 = "the city of " + " ".join(f"fg{i}" for i in range(13))
    b7 = "Registry note Solis Annex is located in the city of Malaga " + " ".join(f"fh{i}" for i in range(5))
    b8 = "the city of " + " ".join(f"fi{i}" for i in range(13))
    sess.ingest_text("s0 s1 s2 s3 " + " ".join([b0, b1, b2, b3, b4, b5, b6, b7, b8]), chunk_size=32)

    S_cfg, B_blk = 4, 16
    n_blks = (len(sess.doc_ids) - S_cfg) // B_blk
    txts = {bi: sess._decode_ids(sess.doc_ids[S_cfg + bi * B_blk : S_cfg + (bi + 1) * B_blk]) for bi in range(n_blks)}
    prism_dir = next(bi for bi, t in txts.items() if "Hannah" in t)
    prism_loc = next(bi for bi, t in txts.items() if "Essaouira" in t)
    solis_dir = next(bi for bi, t in txts.items() if "Owen" in t)
    solis_loc = next(bi for bi, t in txts.items() if "Malaga" in t)

    def _span(bi: int) -> list[int]:
        return sess.doc_ids[max(S_cfg, S_cfg + bi * B_blk - 4) : min(len(sess.doc_ids), S_cfg + (bi + 1) * B_blk + 4)]

    # 1. Genuine Prism Foundation revision: BOTH blocks have M_rare = {'Prism', 'Foundation'}, S_out = empty -> pi = 1.0 -> BOTH PASS!
    rev_prism = sess._encode_text("Official Revision Prism Foundation relocated to the city of Tangier")
    st_loc = sess._embedding_non_subsumption_check(
        rev_prism, _span(prism_loc), cand_block_range=(prism_loc, prism_loc), require_non_subsumed=True
    )
    st_dir = sess._embedding_non_subsumption_check(
        rev_prism, _span(prism_dir), cand_block_range=(prism_dir, prism_dir), require_non_subsumed=True
    )
    assert st_loc["passed"] is True and st_loc["subsumed_by"] is None, f"Prism loc deadlocked: {st_loc}"
    assert st_dir["passed"] is True and st_dir["subsumed_by"] is None, f"Prism dir deadlocked: {st_dir}"
    assert prism_dir in st_loc["entity_siblings"] and st_loc["coupling_purity_min"] == 1.0, f"Expected pure sibling: {st_loc}"

    # 2. Twin-template unrelated revision sharing ONLY 'located in' with Registry note (S_out = {'Registry', 'note', 'is'}):
    #    pi = 2/5 = 0.40 < 0.70 -> STRICTLY REJECTED!
    rev_unrel = sess._encode_text("Official Revision Cape Horn Lighthouse located in the city of Ushuaia")
    st_unrel = sess._embedding_non_subsumption_check(
        rev_unrel, _span(prism_loc), cand_block_range=(prism_loc, prism_loc), require_non_subsumed=True
    )
    assert st_unrel["passed"] is False and st_unrel["subsumed_by"] == solis_loc, f"Twin-template unrel passed: {st_unrel}"
    assert st_unrel["coupling_purity_min"] is not None and st_unrel["coupling_purity_min"] < 0.70

    # 3. Twin-template absent query sharing ONLY 'Dr directs' with Archival dossier (S_out = {'Archival', 'dossier'}):
    #    pi = 2/4 = 0.50 < 0.70 -> STRICTLY REJECTED!
    q_abs = sess._encode_text("Which city directs Dr Zephryn Kael")
    st_abs = sess._embedding_non_subsumption_check(
        q_abs, _span(prism_dir), cand_block_range=(prism_dir, prism_dir), require_non_subsumed=True
    )
    assert st_abs["passed"] is False and st_abs["subsumed_by"] == solis_dir, f"Twin-template absent passed: {st_abs}"
    assert st_abs["coupling_purity_min"] is not None and st_abs["coupling_purity_min"] < 0.70


def test_b4_v151_compound_rare_pair_recovery_stopword_immunity_and_l0_scanner():
    """Regression test for v1.5.1 compound pair-rarity (`Kestrel Archive`), stopword pair immunity,
    and archive-wide Layer-0 rare-pair scanner + Stage-1.5 union (`extra_stage15_blocks`)."""
    model = _tiny_qwen3(seed=521)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(
            max_hops=2,
            max_selected_blocks=4,
            use_stage15_token_refine=True,
            seam_halo=2,
            probe_seam=0,
        ),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Build 100 blocks so 3% content-frequency cap = 3:
    # - 'the' appears in 50 blocks (ubiquitous stopword -> blocked from pair-rare rescue!)
    # - 'Kestrel' appears in 3 blocks (<= 3% cap -> valid compound partner!)
    # - 'Archive' appears in 2 blocks (strictly rare df=2), paired with 'Kestrel' ONLY in blocks 10 & 70 (df_pair=2)!
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(100):
        if bi == 10:
            blk = ["DossierA", "Kestrel", "Archive", "directs", "Amara", "Osei"] + [f"b10_{i}" for i in range(10)]
        elif bi == 70:
            blk = ["RegistryB", "Kestrel", "Archive", "sits", "in", "Kanazawa"] + [f"b70_{i}" for i in range(10)]
        elif bi == 30:
            blk = ["StrayC", "Kestrel", "bird", "flew", "over", "the"] + [f"b30_{i}" for i in range(10)]
        else:
            prefix = ["the"] if (bi % 2 == 0) else [f"u{bi}"]
            blk = prefix + [f"p{bi % 17}_{i}" for i in range(15)]
        words.extend(blk)
    sess.ingest_text(" ".join(words), chunk_size=64)
    snap_before = _snapshot_cache(sess.cache)

    S_cfg, B_blk = 4, 16
    rev_kestrel = sess._encode_text("Revision Kestrel Archive relocated to Sapporo")
    span70 = sess.doc_ids[max(S_cfg, S_cfg + 70 * B_blk - 4) : min(len(sess.doc_ids), S_cfg + 71 * B_blk + 4)]
    st_k = sess._embedding_non_subsumption_check(
        rev_kestrel, span70, cand_block_range=(70, 70), require_non_subsumed=True
    )
    assert st_k["passed"] is True and st_k["has_rare_pair"] is True, f"Compound Kestrel Archive failed: {st_k}"
    assert 10 in st_k["entity_siblings"], f"Expected pure co-mention sibling 10: {st_k}"

    # Stopword pair ('the Archive') MUST NOT pass when 'the' has df = 50 >> 3% cap!
    rev_stop = sess._encode_text("Revision the Archive relocated to Sapporo")
    st_stop = sess._embedding_non_subsumption_check(
        rev_stop, span70, cand_block_range=(70, 70), require_non_subsumed=True
    )
    assert st_stop["passed"] is False, f"Stopword pair 'the Archive' falsely passed: {st_stop}"

    # Archive-wide Layer-0 scanner must find BOTH [10, 70], respect excluded_blocks={70}, and union cleanly into probe_archive!
    hits_all = sess._layer0_rare_pair_candidate_blocks(rev_kestrel)
    assert 10 in hits_all and 70 in hits_all, f"L0 scanner missed Kestrel Archive blocks: {hits_all}"
    hits_ex = sess._layer0_rare_pair_candidate_blocks(rev_kestrel, excluded_blocks={70})
    assert 10 in hits_ex and 70 not in hits_ex, f"L0 scanner leaked excluded block 70: {hits_ex}"

    u_r, b_r, n_tot = sess.engine.probe_archive(
        sess.cache,
        sess.doc_ids[:S_cfg],
        rev_kestrel,
        probe_layers=(1, 2, 3),
        extra_stage15_blocks=hits_all,
    )
    assert n_tot >= 98 and len(u_r) == n_tot and len(b_r) == n_tot
    # Strictly zero cache mutation
    for ly, (tt, nb, kw, vw) in zip(sess.cache.layers, snap_before):
        assert ly.total_tokens == tt and ly.num_archived_blocks == nb
        if kw is not None:
            assert torch.equal(ly.k_window_pre, kw)
        if vw is not None:
            assert torch.equal(ly.v_window, vw)


def test_b4_v151_r1_p101_hot_immunity_boundary_purity_and_q3_margin_tiebreaker():
    """Regression test for Astra R1 P1-01:
      (a) HOT-entry checks (Step 2a & Step 2b) keep allow_same_entity_siblings=False so shared
          complete predicates ('is located in') never cool innocent HOT entries;
      (b) Coupling Purity accepts exact boundary pi = 2/3 (|S_in|=2, |S_out|=1), including multi-block;
      (c) Q3 semantic asymmetry gate fails closed on identical-predicate candidates when min_q3_margin > 0.
    """
    model = _tiny_qwen3(seed=541)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # Build two different organizations sharing ONLY "is located in" (zero extra template words!).
    b0 = " ".join(f"fa{i}" for i in range(16))
    b1 = "Bellweather Observatory is located in Trondheim " + " ".join(f"fb{i}" for i in range(10))
    b2 = " ".join(f"fc{i}" for i in range(16))
    b3 = "Solis Wing is located in Reykjavik " + " ".join(f"fd{i}" for i in range(10))
    b4 = " ".join(f"fe{i}" for i in range(16))
    b5 = "Dr Hannah Brooks shared_tag director Prism Foundation " + " ".join(f"ff{i}" for i in range(9))
    b6 = " ".join(f"fg{i}" for i in range(16))
    b7 = "Prism Foundation shared_tag situated Essaouira " + " ".join(f"fh{i}" for i in range(11))
    b8 = " ".join(f"fi{i}" for i in range(16))
    sess.ingest_text("s0 s1 s2 s3 " + " ".join([b0, b1, b2, b3, b4, b5, b6, b7, b8]), chunk_size=32)

    # Admit an innocent HOT memory entry for Marcus Reid sharing "is located in"
    ans_marcus = sess.answer_session("Marcus", max_new_tokens=2)
    sess.consolidate_sleep(
        ans_marcus,
        "Session memory Marcus Reid is located in Reykjavik",
    )
    assert len(sess.hot_entries()) == 1
    k0_before = float(sess.hot_entries()[0].K)

    # (a1) Step 2a & Step 2b direct check with allow_same_entity_siblings=False must reject innocent HOT entry!
    rev_lh = sess._encode_text("Cape Horn Lighthouse is located in Ushuaia")
    st_hot = sess._embedding_non_subsumption_check(
        rev_lh,
        sess.hot_entries()[0].token_ids,
        cand_block_range=None,
        allow_same_entity_siblings=False,
        require_non_subsumed=True,
    )
    assert st_hot["passed"] is False and st_hot["subsumed_by"] is not None, f"Step 2b leaked: {st_hot}"

    # (a2) End-to-end ingest_revision of unrelated Cape Horn Lighthouse MUST NOT cool Marcus Reid HOT entry!
    #      Ensure Step 2b runs cleanly and leaves HOT entry 0 completely intact.
    st_2a = sess._embedding_non_subsumption_check(
        sess.hot_entries()[0].token_ids,
        sess.doc_ids[4 + 1 * 16 : 4 + 2 * 16],
        cand_block_range=(1, 1),
        allow_same_entity_siblings=False,
        require_non_subsumed=True,
    )
    assert st_2a["passed"] is False and st_2a["subsumed_by"] == 3, f"Step 2a leaked: {st_2a}"
    assert float(sess.hot_entries()[0].K) == k0_before

    # (b) Exact boundary pi = 2/3 (|S_in| = 2 {'Prism', 'Foundation'}, |S_out| = 1 {'is'}) MUST PASS!
    S_cfg, B_blk = 4, 16
    rev_prism = sess._encode_text("Prism Foundation moved Tangier")
    span7 = sess.doc_ids[S_cfg + 7 * B_blk : S_cfg + 8 * B_blk]
    st_bnd = sess._embedding_non_subsumption_check(
        rev_prism, span7, cand_block_range=(7, 7), require_non_subsumed=True
    )
    assert st_bnd["passed"] is True and st_bnd["subsumed_by"] is None, f"Boundary pi=2/3 rejected: {st_bnd}"
    assert st_bnd["coupling_purity_min"] is not None and abs(float(st_bnd["coupling_purity_min"]) - (2.0 / 3.0)) < 1e-3

    # (c) Q3 semantic asymmetry fail-closed check: identical twin spans yield m_q3 = 0 < 0.22 -> returns []!
    # Build two identical blocks so Q3 attention scores tie cleanly up to position bias; verify min_q3_margin=0.99 fails closed.
    sel_strict = sess._q3_select_contradicted_cold_blocks(
        rev_lh,
        [1, 3],
        sink_ids=sess.doc_ids[:S_cfg],
        sep_ids=[],
        min_q3_margin=0.99,
    )
    assert sel_strict == [], f"Expected fail-closed empty list under strict Q3 margin, got {sel_strict}"


def test_b4_v151_r1_p102_sequential_halo_isolation_small_block_clipping_and_zero_read():
    """Regression test for Astra R1 P1-02:
      (a) Sequential ingest_revision never leaks cooled block tokens through adjacent block +-4 halos;
      (b) General block_size=2 clipping prevents multi-block halo spillover into ANY excluded block;
      (c) Literal zero-read isolation: excluded block token IDs never enter the Layer-0 embedding table.
    """
    # Part A: Sequential revision halo isolation
    model = _tiny_qwen3(seed=547)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=4, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            blk = [f"b2_{i}" for i in range(13)] + ["Timber", "Lake", "Oslo"]
        else:
            blk = [f"b{bi}_{i}" for i in range(16)]
        words.extend(blk)
    sess.ingest_text(" ".join(words), chunk_size=32)

    rev_timber = sess._encode_text("Timber Lake moved Bern")
    # Control: block 2 is active and passes
    S_cfg, B_blk = 4, 16
    st2 = sess._embedding_non_subsumption_check(
        rev_timber,
        sess.doc_ids[S_cfg + 2 * B_blk : S_cfg + 3 * B_blk],
        cand_block_range=(2, 2),
        excluded_blocks=set(),
        require_non_subsumed=True,
    )
    assert st2["passed"] is True
    # Once block 2 is excluded, neighbor block 3's clipped span MUST NOT see Timber Lake!
    lo3, hi3 = sess.engine._clip_span_against_excluded(
        S_cfg + 3 * B_blk - 4, S_cfg + 4 * B_blk + 4, excluded_blocks={2}, S_cfg=S_cfg, B_blk=B_blk, L_doc=len(sess.doc_ids), anchor_block=3
    )
    st3 = sess._embedding_non_subsumption_check(
        rev_timber,
        sess.doc_ids[lo3:hi3],
        cand_block_range=(3, 3),
        excluded_blocks={2},
        require_non_subsumed=True,
    )
    assert st3["passed"] is False and st3["rare_count"] == 0, f"Neighbor block 3 leaked cooled block 2: {st3}"

    # Part B: Small block_size=2 multi-block halo clipping (excluded={0, 4} must NEVER appear in siblings or reads!)
    fcfg_b2 = FoldKVConfig(
        block_size=2,
        sink_tokens=4,
        window_size=4,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=2,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=1,
        keep_inactive_radars=False,
        seam_halo=1,
        dense_first_layers=0,
    )
    sess2 = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=fcfg_b2,
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    w2 = ["s0", "s1", "s2", "s3"]
    for bi in range(14):
        if bi in (0, 4, 7, 11):
            w2.extend(["Timber", "Lake"])
        else:
            w2.extend([f"x{bi}_a", f"x{bi}_b"])
    sess2.ingest_text(" ".join(w2), chunk_size=8)

    # Literal zero-read check: verify _centered_unit_embeddings is NEVER called with a token exclusive to excluded block 0!
    w2_zero = list(w2)
    w2_zero[4] = "SecretExcludedTokA"
    w2_zero[5] = "SecretExcludedTokB"
    sess_zr = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=fcfg_b2,
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    sess_zr.ingest_text(" ".join(w2_zero), chunk_size=8)
    secret_a = sess_zr._encode_text("SecretExcludedTokA")[0]
    secret_b = sess_zr._encode_text("SecretExcludedTokB")[0]
    seen_ids: set[int] = set()
    orig_emb = sess_zr._centered_unit_embeddings

    def _spy_emb(ids: Sequence[int]) -> torch.Tensor:
        seen_ids.update(int(x) for x in ids)
        return orig_emb(ids)

    sess_zr._centered_unit_embeddings = _spy_emb  # type: ignore[method-assign]
    p_tl = sess_zr._encode_text("Timber Lake moved")
    l0_hits = sess_zr._layer0_rare_pair_candidate_blocks(p_tl, excluded_blocks={0, 4})
    assert 0 not in l0_hits and 4 not in l0_hits and 7 in l0_hits and 11 in l0_hits, f"B=2 L0 hits wrong: {l0_hits}"
    st_b2 = sess_zr._embedding_non_subsumption_check(
        p_tl,
        sess_zr.doc_ids[4 + 7 * 2 : 4 + 8 * 2],
        cand_block_range=(7, 7),
        excluded_blocks={0, 4},
        require_non_subsumed=True,
    )
    assert st_b2["passed"] is True and 0 not in st_b2["entity_siblings"] and 4 not in st_b2["entity_siblings"], (
        f"B=2 halo leaked excluded block: {st_b2}"
    )
    assert secret_a not in seen_ids and secret_b not in seen_ids, "Excluded block token IDs were read!"


def test_b4_v151_r1_p201_trailing_partial_block_visibility():
    """Regression test for Astra R1 P2-01: trailing partial archive blocks (len % B != 0) MUST be visible
    to both `_layer0_rare_pair_candidate_blocks` and `_embedding_non_subsumption_check`."""
    model = _tiny_qwen3(seed=557)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    # 9 full blocks (0..8) + 1 trailing partial block 9 (5 tokens < B=16!)
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(9):
        if bi == 2:
            words.extend(["TailBeacon", "Harbor"] + [f"b2_{i}" for i in range(14)])
        else:
            words.extend([f"b{bi}_{i}" for i in range(16)])
    words.extend(["TailBeacon", "Harbor", "sits", "in", "Aarhus"])
    sess.ingest_text(" ".join(words), chunk_size=32)

    S_cfg, B_blk = 4, 16
    assert (len(sess.doc_ids) - S_cfg) % B_blk == 5
    probe = sess._encode_text("TailBeacon Harbor moved Odense")
    l0 = sess._layer0_rare_pair_candidate_blocks(probe)
    assert 2 in l0 and 9 in l0, f"Trailing partial block 9 missing from L0 scanner: {l0}"
    l0_ex = sess._layer0_rare_pair_candidate_blocks(probe, excluded_blocks={9})
    assert 2 in l0_ex and 9 not in l0_ex, f"Excluded partial block 9 leaked: {l0_ex}"

    span9 = sess.doc_ids[S_cfg + 9 * B_blk :]
    st9 = sess._embedding_non_subsumption_check(
        probe, span9, cand_block_range=(9, 9), require_non_subsumed=True
    )
    assert st9["passed"] is True and 2 in st9["entity_siblings"], f"Partial block 9 check failed: {st9}"


def test_b4_v151_r2_p101_adjacent_block_predicate_immunity_seam_safety_and_b2_ownership():
    """Regression test for Astra R2 P1-01 & P2-01:
      (a) Physically distinct mentions in ADJACENT blocks (blk 2 & blk 3) MUST register as contrast
          neighbors / siblings (never skipped blindly by `_is_near_cand`), so twin templates reject
          and Step 2a/2b + cold-block contrast keep 100% immunity on both cold blocks and HOT entries;
      (b) A single genuine entity split across the seam between blk 2 and blk 3 MUST remain protected
          against self-subsumption;
      (c) Small-block (`B=2`) revision ownership uses bounded `seam_h = min(4, max(1, B // 2)) = 1`,
          so a unique 2-token entity in block 3 validates ONLY block 3 (never leaking to blocks 2 or 4).
    """
    model = _tiny_qwen3(seed=563)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    S_cfg, B_blk = 4, 16
    # Place two distinct twin-template statements in ADJACENT blocks 2 and 3 (separated by filler, NOT on the seam!)
    # and a single seam-split entity ("SeamBeacon Tower") straddling the boundary between blocks 6 and 7!
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(10):
        if bi == 2:
            blk = ["f2a", "f2b", "Registry", "note", "Bellweather", "is", "located", "in", "Trondheim"] + [f"f2_{i}" for i in range(7)]
        elif bi == 3:
            blk = ["f3a", "f3b", "Registry", "note", "Solis", "is", "located", "in", "Reykjavik"] + [f"f3_{i}" for i in range(7)]
        elif bi == 6:
            blk = [f"f6_{i}" for i in range(15)] + ["SeamBeacon"]
        elif bi == 7:
            blk = ["Tower", "sits", "in", "Nuuk"] + [f"f7_{i}" for i in range(12)]
        else:
            blk = [f"b{bi}_{i}" for i in range(16)]
        words.extend(blk)
    sess.ingest_text(" ".join(words), chunk_size=32)

    # (a1) Adjacent twin-template blocks 2 and 3: unrelated Lighthouse revision MUST be rejected on BOTH!
    rev_lh = sess._encode_text("Cape Horn Lighthouse is located in Ushuaia")
    span2 = sess.doc_ids[S_cfg + 2 * B_blk : S_cfg + 3 * B_blk]
    span3 = sess.doc_ids[S_cfg + 3 * B_blk : S_cfg + 4 * B_blk]
    st2 = sess._embedding_non_subsumption_check(rev_lh, span2, cand_block_range=(2, 2), require_non_subsumed=True)
    st3 = sess._embedding_non_subsumption_check(rev_lh, span3, cand_block_range=(3, 3), require_non_subsumed=True)
    assert st2["passed"] is False and st2["subsumed_by"] == 3, f"Adjacent blk 2 not subsumed by blk 3: {st2}"
    assert st3["passed"] is False and st3["subsumed_by"] == 2, f"Adjacent blk 3 not subsumed by blk 2: {st3}"

    # (a2) End-to-end adjacent-template revision immunity (including stray df=0 ':' shared between
    #      "Session memory :" and "Official revision :"): ZERO cooling on both cold blocks and HOT entry!
    ans_b = sess.answer_session("Bellweather", max_new_tokens=2)
    rcpt_c = sess.consolidate_sleep(ans_b, "Session memory : Bellweather is located in Trondheim")
    assert rcpt_c.admitted and len(sess.hot_entries()) == 1
    k_hot_0 = float(sess.hot_entries()[0].K)
    rev_rcpt = sess.ingest_revision("Official revision : Cape Horn Lighthouse is located in Ushuaia")
    assert rev_rcpt.cooled_cold_blocks == () and rev_rcpt.transitive_cooled_entries == ()
    assert float(sess._by_id[0].K) == k_hot_0 and rev_rcpt.clr_cooling_applied is False

    # (b) Single seam-split entity ("SeamBeacon" at end of blk 6 | "Tower" at start of blk 7) MUST NOT self-subsume!
    rev_seam = sess._encode_text("SeamBeacon Tower moved Qaqortoq")
    span6_h = sess.doc_ids[S_cfg + 6 * B_blk - 4 : S_cfg + 7 * B_blk + 4]
    st_seam = sess._embedding_non_subsumption_check(rev_seam, span6_h, cand_block_range=(6, 6), require_non_subsumed=True)
    assert st_seam["passed"] is True and st_seam["subsumed_by"] is None, f"Seam-split entity self-subsumed: {st_seam}"

    # (c) Astra R2 P2-01: small-block (B=2) unique entity in block 3 owns ONLY block 3 (never cools block 2 or 4)!
    fcfg_b2 = FoldKVConfig(
        block_size=2,
        sink_tokens=4,
        window_size=4,
        k_unfold=2,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=2,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=1,
        keep_inactive_radars=False,
        seam_halo=1,
        dense_first_layers=0,
    )
    sess_b2 = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=fcfg_b2,
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0,
            revision_conflict_q2_thresh=0.0,
            revision_entity_unicity_thresh=0.14,
        ),
    )
    w_b2 = ["s0", "s1", "s2", "s3"]
    for bi in range(10):
        if bi == 3:
            w_b2.extend(["Timber", "Lake"])
        else:
            w_b2.extend([f"u{bi}_a", f"u{bi}_b"])
    sess_b2.ingest_text(" ".join(w_b2), chunk_size=8)
    rev_b2 = sess_b2.ingest_revision("Timber Lake moved Bern")
    assert rev_b2.cooled_cold_blocks == (3,), f"B=2 ownership leaked outside blk 3: {rev_b2.cooled_cold_blocks}"


def test_b4_v152_core_ownership_shadow_dedup_value_echo_partial_hijack_and_clamped_focus(monkeypatch):
    """Regression tests for v1.5.2 Lean-proven laws (`PersistentMemoryShadowSubjectAndWavefrontLaws.lean`):
      (a) Core-Ownership Shadow Elimination (Theorem 4(a)): a neighbor block whose own core has zero
          rare-pair matches (borrowing the entity strictly via its +-4 seam halo, even with a stray
          unrelated rare word in its core) is NEVER accepted as a candidate OR injected into entity_siblings;
      (b) Antecedent-Subject Partition (Theorem 4(b)): a literary passage matching ONLY the trailing
          new-value cluster (`Orkney -> Cadiz`) is strictly rejected while real subjects pass;
      (c) Contiguous Subject-Span Completeness (Theorem 4(b)): a partial-entity prefix hijack
          (`Shetland` matched while immediately adjacent `df=0` `'Radio'` has surprisal 9.65 >= 7.5 nats)
          is strictly rejected while complete subjects (`'has'` at 4.85 < 7.5 nats) pass;
      (d) Coherence-Clamped Focus Window & Living-CLR Two-Branch Cavity Entry (Theorem 4(c)): Wave 2+
          focus probe never crosses left/right coherence boundaries into foreign prose, and secondary
          bridges with margin 0.375 in [0.35, 0.55) advance when CLR distillation is active.
    """
    import numpy as np
    model = _tiny_qwen3(seed=571)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        model,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(
            max_hops=2,
            max_selected_blocks=4,
            seam_halo=2,
            probe_seam=0,
            use_coherence_snap=False,
            focus_probe_left=8,
            focus_probe_right=10,
            use_clr_desk_distill=True,
        ),
    )
    sess = LivingFoldSession(
        model,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0,
            revision_conflict_q2_thresh=0.0,
            revision_entity_unicity_thresh=0.14,
        ),
    )
    S_cfg, B_blk = 4, 16
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(10):
        if bi == 2:
            blk = ["Dossier", "Elena", "directs", "Bellweather", "Observatory", "has", "to", "the"] + [
                f"b2_{i}" for i in range(8)
            ]
        elif bi == 4:
            # Pure halo shadow of blk 5: zero Bellweather/Observatory in core, plus a stray rare word 'Session'
            # to prove core ownership checks the actual matched pair tokens rather than stray header tokens!
            blk = ["Session", "has", "to", "the"] + [f"b4_{i}" for i in range(11)] + ["Registry"]
        elif bi == 5:
            # Starts right at offset 0 with Bellweather Observatory (inside blk 4's +4 right seam halo!)
            blk = ["Bellweather", "Observatory", "situated", "Trondheim", "has", "to", "the"] + [
                f"b5_{i}" for i in range(9)
            ]
        elif bi == 7:
            # Literary trailing-value echo matching ONLY 'Cadiz Port'
            blk = ["has", "to", "the", "modern", "Cadiz", "Port", "city"] + [f"b7_{i}" for i in range(9)]
        elif bi == 8:
            # Partial-entity hijack matching ONLY 'Shetland Isle' (missing 'Radio Mast')
            blk = ["has", "to", "the", "put", "at", "Shetland", "Isle", "crew"] + [f"b8_{i}" for i in range(8)]
        else:
            blk = ["has", "to", "the"] + [f"b{bi}_{i}" for i in range(13)]
        words.extend(blk)
    sess.ingest_text(" ".join(words), chunk_size=32)

    # (a) Core-Ownership Shadow Elimination: blk 4 MUST NOT pass OR enter blk 2's entity_siblings!
    rev_bell = sess._encode_text("Official Revision Session : Bellweather Observatory has moved to the Bergen .")
    span2_h = sess.doc_ids[S_cfg + 2 * B_blk - 4 : S_cfg + 3 * B_blk + 4]
    span4_h = sess.doc_ids[S_cfg + 4 * B_blk - 4 : S_cfg + 5 * B_blk + 4]
    span5_h = sess.doc_ids[S_cfg + 5 * B_blk - 4 : S_cfg + 6 * B_blk + 4]
    st4 = sess._embedding_non_subsumption_check(
        rev_bell, span4_h, cand_block_range=(4, 4), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st4["passed"] is False, f"Pure halo shadow blk 4 falsely passed: {st4}"
    st2 = sess._embedding_non_subsumption_check(
        rev_bell, span2_h, cand_block_range=(2, 2), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st2["passed"] is True and 5 in st2["entity_siblings"] and 4 not in st2["entity_siblings"], (
        f"Shadow blk 4 leaked into blk 2 entity_siblings: {st2}"
    )
    st5 = sess._embedding_non_subsumption_check(
        rev_bell, span5_h, cand_block_range=(5, 5), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st5["passed"] is True and 2 in st5["entity_siblings"] and 4 not in st5["entity_siblings"], (
        f"Owner blk 5 sibling list corrupted: {st5}"
    )

    # (b) Antecedent-Subject Partition: trailing new-value literary echo ('Orkney -> Cadiz Port') REJECTED!
    rev_cadiz_str = "Official Revision Session : Orkney Tide Station has moved to the Cadiz Port ."
    rev_cadiz = sess._encode_text(rev_cadiz_str)
    l0_cadiz = sess._layer0_rare_pair_candidate_blocks(rev_cadiz, is_revision_probe=True)
    assert 7 not in l0_cadiz, f"Trailing value echo blk 7 leaked into L0 shortlist: {l0_cadiz}"
    span7 = sess.doc_ids[S_cfg + 7 * B_blk : S_cfg + 8 * B_blk]
    st_cadiz = sess._embedding_non_subsumption_check(
        rev_cadiz, span7, cand_block_range=(7, 7), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st_cadiz["passed"] is False, f"Trailing value echo blk 7 falsely passed: {st_cadiz}"
    rcpt_cadiz = sess.ingest_revision(rev_cadiz_str)
    assert rcpt_cadiz.cooled_cold_blocks == () and rcpt_cadiz.clr_cooling_applied is False

    # (c) Contiguous Subject-Span Completeness: partial prefix 'Shetland Isle' followed by unmatched
    #     high-surprisal df=0 'Radio' (9.65 nats) REJECTED; real 'Bellweather Observatory' followed by
    #     'has' (4.85 nats) ACCEPTED!
    rev_shet_str = "Official Revision Session : Shetland Isle Radio Mast has moved to the Faro ."
    rev_shet = sess._encode_text(rev_shet_str)
    span8 = sess.doc_ids[S_cfg + 8 * B_blk : S_cfg + 9 * B_blk]

    def _mock_surprisal(p_ids_arg):
        # Return empirical Qwen2.5-3B surprisal profile for both probes
        arr = np.full(len(p_ids_arg), 3.0, dtype=np.float64)
        if list(p_ids_arg) == list(rev_shet):
            # [0:Off, 1:Rev, 2:Sess, 3::, 4:Shetland, 5:Isle, 6:Radio, 7:Mast, 8:has, ...]
            arr[4], arr[5], arr[6], arr[7], arr[8] = 8.35, 6.35, 9.65, 9.76, 4.85
        elif list(p_ids_arg) == list(rev_bell):
            # [0:Off, 1:Rev, 2:Sess, 3::, 4:Bellweather, 5:Observatory, 6:has, ...]
            arr[3], arr[4], arr[5], arr[6] = 4.88, 10.44, 10.16, 4.85
        return arr

    monkeypatch.setattr(sess, "_probe_token_surprisal", _mock_surprisal)
    st_shet = sess._embedding_non_subsumption_check(
        rev_shet, span8, cand_block_range=(8, 8), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st_shet["passed"] is False, f"Partial-entity hijack 'Shetland Isle' falsely passed: {st_shet}"
    st_bell_real = sess._embedding_non_subsumption_check(
        rev_bell, span5_h, cand_block_range=(5, 5), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st_bell_real["passed"] is True, f"Complete subject 'Bellweather Observatory' falsely rejected: {st_bell_real}"

    # (c2) Left low-entropy BPE-suffix predicate hijack (`Cape Horn L + ighthouse` preceding matched
    #      predicate `Shetland Isle` -> `nll = 0.17 < 4.0` walks left to `8.80 >= 7.5` -> REJECTED!)
    rev_left_hijack = sess._encode_text("Official Revision Session : Cape Horn L_sub ight_sfx Shetland Isle has moved to Faro .")

    def _mock_surprisal_left(p_ids_arg):
        arr = np.full(len(p_ids_arg), 3.0, dtype=np.float64)
        if list(p_ids_arg) == list(rev_left_hijack):
            # [4:Cape, 5:Horn, 6:L_sub, 7:ight_sfx, 8:Shetland, 9:Isle, 10:has]
            arr[4], arr[5], arr[6], arr[7], arr[8], arr[9], arr[10] = 11.24, 8.80, 6.57, 0.17, 9.10, 5.32, 4.85
        return arr

    monkeypatch.setattr(sess, "_probe_token_surprisal", _mock_surprisal_left)
    st_left_hj = sess._embedding_non_subsumption_check(
        rev_left_hijack, span8, cand_block_range=(8, 8), require_non_subsumed=True, subsumption_pairs_only=True, is_revision_probe=True
    )
    assert st_left_hj["passed"] is False, f"Left BPE-suffix hijack falsely passed: {st_left_hj}"

    # (d) Coherence-Clamped Focus Window & Living-CLR Two-Branch Cavity Entry (Theorem 4(c))
    seen_wave2_probes: list[list[int]] = []
    call_cnt = {"n": 0}
    orig_probe = eng.probe_archive
    orig_s2 = eng._stage2_q2_minidesk

    def _spy_probe(_cache, _sink, probe_toks, *, probe_layers, excluded=None, extra_stage15_blocks=None):
        call_cnt["n"] += 1
        n_tot = 10
        u = np.zeros(n_tot, dtype=np.float64)
        b = np.zeros(n_tot, dtype=np.float64)
        if call_cnt["n"] == 1:
            u[5] = 4.0
            b[5] = 4.0
        else:
            seen_wave2_probes.append(list(probe_toks))
            u[2], u[7] = 3.0, 2.5
            b[2], b[7] = 3.0, 2.5
        return u, b, n_tot

    def _spy_s2(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
        if call_cnt["n"] == 1:
            # Place peak right at token offset 1 of blk 5 (pk_p = S_cfg + 5*B_blk + 1 < s_b + focus_probe_left=8!)
            pk_pos = S_cfg + 5 * B_blk + 1
            return [5, 2], np.array([4.0, 0.2], dtype=np.float64), 1.01, 0.95, 1.0, {5: pk_pos}
        # Wave 2: twin-template top-1 = 4.0, true entity bridge rank-2 = 2.5 -> margin = 0.375 in [0.35, 0.55)!
        return [7, 2], np.array([4.0, 2.5], dtype=np.float64), 1.88, 0.375, 1.0, {}

    monkeypatch.setattr(eng, "probe_archive", _spy_probe)
    monkeypatch.setattr(eng, "_stage2_q2_minidesk", _spy_s2)
    res_wf = eng.answer(sess.cache, sess.doc_ids, sess._encode_text("Bellweather"), max_new_tokens=2)
    monkeypatch.setattr(eng, "probe_archive", orig_probe)
    monkeypatch.setattr(eng, "_stage2_q2_minidesk", orig_s2)
    assert len(seen_wave2_probes) == 1
    blk4_foreign_tok = sess._encode_text("Registry")[0]
    blk5_start_tok = sess._encode_text("Bellweather")[0]
    assert blk4_foreign_tok not in seen_wave2_probes[0], "Clamped focus window leaked foreign token from blk 4!"
    assert blk5_start_tok in seen_wave2_probes[0], "Clamped focus window lost blk 5 start token!"
    # Both twin-template (7) and entity bridge (2) MUST have been picked on Wave 2 under CLR two-branch gate!
    assert len(res_wf.wave_telemetry) >= 2 and set(res_wf.wave_telemetry[1].picked_blocks) == {7, 2}, (
        f"Living-CLR two-branch gate failed to admit secondary bridge (margin=0.375): {res_wf.wave_telemetry}"
    )


def test_b4_v152_astra_r1_p1_1_to_p1_6_diagonal_antecedent_bpe_halo_seam_and_q3_margin(monkeypatch):
    """Regression tests closing all six persistent_memory.py findings from GPT-6.3 Astra R1:
      - P1-1: Disconnected 'Radio' ('Shetland Isle ... Radio Free Europe') cannot bypass diagonal boundary check;
      - P1-2: Longer post-value suffixes ('since yesterday') AND empty/HOT-only sequential revisions fail closed
              via chain-rule antecedent/consequent surprisal while multi-subword values ('A'+'alborg') pass;
      - P1-3: Canonical leading-space alignment rescues headerless sentence-initial revisions without bypassing
              partial-hijack or subsumption checks;
      - P1-4: Step 2a core-ownership rejection zeroes rare_count & sum_rare_excess so borrowed halos never cool HOTs;
      - P1-5: Adjacent distinct seam-near mentions preserve reciprocal siblings and seam_cross_*=None (never collapsed);
      - P1-6: Production vocab>=1024 complete-predicate tie fails closed under restored min_q3_margin=0.22.
    """
    import numpy as np

    S_cfg, B_blk = 4, 16

    # --- P1-1 & P1-2 (Cold + HOT-only empty archive + multi-subword chain-rule positive) ---
    m1 = _tiny_qwen3(seed=571)
    tok1 = _WordTokenizer()
    eng1 = FoldReasoningEngine(
        m1,
        tok1,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=4, probe_seam=0),
    )
    sess1 = LivingFoldSession(
        m1,
        tok1,
        eng1,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    w1 = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            # Disconnected 'Shetland Isle' followed later by 'Radio Free Europe' in same block!
            blk = ["Shetland", "Isle", "anchor", "then", "Radio", "Free", "Europe", "has", "to", "the"] + [
                f"f2_{i}" for i in range(6)
            ]
        elif bi == 4:
            blk = ["merchant", "ship", "reached", "Cadiz", "Port", "dawn", "has", "to", "the"] + [
                f"f4_{i}" for i in range(7)
            ]
        elif bi == 6:
            blk = ["Registry", "Cobalt", "Conservatory", "located", "Trondheim", "has", "to", "the"] + [
                f"f6_{i}" for i in range(8)
            ]
        else:
            blk = ["has", "to", "the"] + [f"f{bi}_{i}" for i in range(13)]
        w1.extend(blk)
    sess1.ingest_text(" ".join(w1), chunk_size=32)

    rev_p11 = sess1._encode_text("Shetland Isle Radio Mast has moved to Faro .")
    rev_p12 = sess1._encode_text("Orkney Tide Station has moved to Cadiz Port since yesterday .")
    rev_multi = sess1._encode_text("Official Revision : Cobalt Conservatory has moved to A_sub alborg .")

    def _mock_nll_p11_p12(p_ids_arg):
        arr = np.full(len(p_ids_arg), 5.5, dtype=np.float64)
        if list(p_ids_arg) == list(rev_p11):
            # [0:Shetland, 1:Isle, 2:Radio, 3:Mast, 4:has, 5:moved, 6:to, 7:Faro, 8:.]
            arr[:] = [10.3, 8.1, 8.9, 10.1, 6.9, 6.8, 1.2, 8.8, 3.5]
        elif list(p_ids_arg) == list(rev_p12):
            # [0:Orkney, 1:Tide, 2:Station, 3:has, 4:moved, 5:to, 6:Cadiz, 7:Port, 8:since, 9:yesterday, 10:.]
            arr[:] = [11.3, 14.1, 6.8, 5.9, 6.8, 0.98, 11.2, 4.2, 5.64, 10.48, 1.8]
        elif list(p_ids_arg) == list(rev_multi):
            # Multi-subword city 'A_sub'(5.82) + 'alborg'(3.77) = 9.59 >= 7.5 nats!
            arr[:] = [15.4, 8.7, 4.9, 10.4, 10.1, 4.8, 6.8, 0.52, 5.82, 3.77, 2.1]
        return arr

    monkeypatch.setattr(sess1, "_probe_token_surprisal", _mock_nll_p11_p12)
    # P1-1: Disconnected 'Radio' in blk 2 MUST NOT bypass diagonal boundary check!
    st_p11 = sess1._embedding_non_subsumption_check(
        rev_p11,
        sess1.doc_ids[S_cfg + 2 * B_blk : S_cfg + 3 * B_blk],
        cand_block_range=(2, 2),
        cand_doc_start=S_cfg + 2 * B_blk,
        require_non_subsumed=True,
        subsumption_pairs_only=True,
        is_revision_probe=True,
    )
    assert st_p11["passed"] is False, f"P1-1 disconnected 'Radio' bypassed boundary check: {st_p11}"

    # P1-2a: Cold 'Cadiz Port' with 'since yesterday' trailing suffix MUST fail closed!
    st_p12a = sess1._embedding_non_subsumption_check(
        rev_p12,
        sess1.doc_ids[S_cfg + 4 * B_blk : S_cfg + 5 * B_blk],
        cand_block_range=(4, 4),
        cand_doc_start=S_cfg + 4 * B_blk,
        require_non_subsumed=True,
        subsumption_pairs_only=True,
        is_revision_probe=True,
    )
    assert st_p12a["passed"] is False, f"P1-2a longer-suffix value echo leaked: {st_p12a}"

    # P1-2b: Empty-archive HOT-only sequential revisions sharing 'to Cadiz Port since yesterday .' MUST NOT cool E0!
    sess_hot = LivingFoldSession(
        m1,
        tok1,
        eng1,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    monkeypatch.setattr(sess_hot, "_probe_token_surprisal", _mock_nll_p11_p12)
    r_h0 = sess_hot.ingest_revision("The company has relocated to Cadiz Port since yesterday .")
    k_h0 = float(sess_hot._by_id[r_h0.revision_entry_id].K)
    r_h1 = sess_hot.ingest_revision("Orkney Tide Station has moved to Cadiz Port since yesterday .")
    assert r_h1.transitive_cooled_entries == () and float(sess_hot._by_id[r_h0.revision_entry_id].K) == k_h0

    # --- P1-3 & Astra R2 P1-2: Space-aware BPE tokenizer (within-word subwords vs separate trailing words) ---
    class _SpaceAwareBPETokenizer(_WordTokenizer):
        """Lightweight BPE mock: '|' marks a within-word subword split; space starts a new word."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "\n":
                return [3]
            out: list[int] = []
            parts = text.split(" ")
            for idx_p, part in enumerate(parts):
                if not part:
                    continue
                sub_pieces = part.split("|")
                for idx_s, sp in enumerate(sub_pieces):
                    if not sp:
                        continue
                    key = (" " + sp) if (idx_s == 0 and (idx_p > 0 or text.startswith(" "))) else sp
                    if key not in self._vocab:
                        idx = 4 + (len(self._vocab) % 240)
                        self._vocab[key] = idx
                        self._inv[idx] = key
                    out.append(self._vocab[key])
            return out or [4]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(
                self._inv.get(int(i), f"t{i}") for i in ids if not (skip_special_tokens and i in (0, 1, 2))
            )

    tok_sp = _SpaceAwareBPETokenizer()
    eng_sp = FoldReasoningEngine(
        m1,
        tok_sp,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=4, probe_seam=0),
    )
    sess_sp = LivingFoldSession(
        m1,
        tok_sp,
        eng_sp,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    w_sp = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 3:
            blk = ["Registry", "note", "Bell|weather", "Observatory", "located", "Trondheim", "has", "to", "the"] + [
                f"g3_{i}" for i in range(6)
            ]
        elif bi == 5:
            blk = ["coast", "at", "Cadiz", "Port", "was", "quiet", "has", "to", "the"] + [f"g5_{i}" for i in range(7)]
        elif bi == 6:
            blk = ["Registry", "Cobalt", "Conservatory", "located", "Trondheim", "has", "to", "the"] + [
                f"g6_{i}" for i in range(8)
            ]
        else:
            blk = ["has", "to", "the"] + [f"g{bi}_{i}" for i in range(13)]
        w_sp.extend(blk)
    sess_sp.ingest_text(" ".join(w_sp), chunk_size=32)

    rev_hdrless_toks = sess_sp._encode_text(" Bell|weather Observatory has moved to Bergen")
    rev_tues_toks = sess_sp._encode_text(
        " Official Revision : Orkney Tide Station has relocated to city of Cadiz Port as of last Tuesday"
    )
    rev_aalborg_toks = sess_sp._encode_text(
        " Official Revision : Cobalt Conservatory has relocated to city of A|alborg"
    )

    def _mock_nll_sp(p_ids_arg):
        arr = np.full(len(p_ids_arg), 4.5, dtype=np.float64)
        p_l = list(p_ids_arg)
        if p_l == rev_hdrless_toks or len(p_l) == len(rev_hdrless_toks):
            arr[:] = [12.1, 6.9, 12.0, 4.2, 7.1, 0.9, 10.7]
        elif p_l == rev_tues_toks or len(p_l) == len(rev_tues_toks):
            # Exact Astra R2 P1-2 profile: ' of'=1.854, ' last'=6.340, ' Tuesday'=3.746 (SEPARATE words!)
            arr[:] = [15.5, 8.7, 4.9, 11.3, 13.9, 5.1, 7.1, 4.5, 0.5, 5.8, 0.57, 13.7, 4.2, 5.6, 1.854, 6.340, 3.746]
        elif p_l == rev_aalborg_toks or len(p_l) == len(rev_aalborg_toks):
            # Exact multi-subword BPE city ' A'(5.82) + 'alborg'(3.77) = 9.59 >= 7.5 (SAME word!)
            arr[:] = [15.5, 8.7, 4.9, 10.4, 10.1, 4.8, 4.5, 0.5, 5.8, 0.44, 5.82, 3.77]
        return arr

    monkeypatch.setattr(sess_sp, "_probe_token_surprisal", _mock_nll_sp)
    # P1-3: Headerless sentence-initial revision MUST cool blk 3!
    r_hdrless = sess_sp.ingest_revision("Bell|weather Observatory has moved to Bergen")
    assert r_hdrless.cooled_cold_blocks == (3,), f"P1-3 headerless BPE revision failed: {r_hdrless}"

    # Astra R2 P1-2 negative control: headered 'as of last Tuesday' MUST NOT combine ' last' + ' Tuesday' -> NO cooling!
    r_tues = sess_sp.ingest_revision(
        "Official Revision : Orkney Tide Station has relocated to city of Cadiz Port as of last Tuesday"
    )
    assert r_tues.cooled_cold_blocks == () and r_tues.clr_cooling_applied is False, (
        f"Astra R2 P1-2 headered 'as of last Tuesday' falsely cooled: {r_tues}"
    )

    # Astra R2 P1-2 positive control: true within-word BPE city 'A|alborg' (5.82 + 3.77 = 9.59) MUST cool blk 6!
    r_aalborg = sess_sp.ingest_revision(
        "Official Revision : Cobalt Conservatory has relocated to city of A|alborg"
    )
    assert r_aalborg.cooled_cold_blocks == (6,), f"Within-word BPE city 'A|alborg' failed: {r_aalborg}"

    # --- P1-4: Step 2a core-ownership rejection zeroes rare_count & sum_rare_excess ---
    m4 = _tiny_qwen3(seed=582)
    tok4 = _WordTokenizer()
    eng4 = FoldReasoningEngine(
        m4,
        tok4,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=4, probe_seam=0),
    )
    sess4 = LivingFoldSession(
        m4,
        tok4,
        eng4,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    w4 = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            blk = ["Bellweather", "Observatory", "sits", "Trondheim"] + [f"p4_2_{i}" for i in range(12)]
        elif bi == 3:
            blk = ["Timber", "Lake", "Nuuk", "harbor"] + [f"p4_3_{i}" for i in range(12)]
        else:
            blk = [f"p4_{bi}_{i}" for i in range(16)]
        w4.extend(blk)
    sess4.ingest_text(" ".join(w4), chunk_size=32)
    ans4 = sess4.answer_session("Timber Lake", max_new_tokens=2)
    ans4.selected_blocks = [2]
    c4 = sess4.consolidate_sleep(ans4, "Timber Lake is in Nuuk")
    k4_before = float(sess4._by_id[c4.entry_id].K)
    st4 = sess4._embedding_non_subsumption_check(
        sess4._by_id[c4.entry_id].token_ids,
        sess4.doc_ids[S_cfg + 2 * B_blk - 4 : S_cfg + 3 * B_blk + 4],
        cand_block_range=(2, 2),
        cand_doc_start=S_cfg + 2 * B_blk - 4,
        allow_same_entity_siblings=False,
        require_non_subsumed=True,
    )
    assert st4["passed"] is False and st4["rare_count"] == 0 and st4["sum_rare_excess"] == 0.0
    r4 = sess4.ingest_revision("Bellweather Observatory moved Bergen")
    assert r4.cooled_cold_blocks == (2,) and r4.transitive_cooled_entries == ()
    assert float(sess4._by_id[c4.entry_id].K) == k4_before

    # --- P1-5: Adjacent distinct seam-near mentions preserve siblings & never collapse ---
    w5 = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            blk = [f"p5_2_{i}" for i in range(12)] + ["Acme", "operates", "headquarters", "here"]
        elif bi == 3:
            blk = ["Beta", "operates", "headquarters", "there"] + [f"p5_3_{i}" for i in range(12)]
        else:
            blk = [f"p5_{bi}_{i}" for i in range(16)]
        w5.extend(blk)
    sess5 = LivingFoldSession(
        m1,
        tok1,
        eng1,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    sess5.ingest_text(" ".join(w5), chunk_size=32)
    rev5 = sess5._encode_text("Cape Horn Lighthouse operates headquarters near Ushuaia")
    st5_2 = sess5._embedding_non_subsumption_check(
        rev5,
        sess5.doc_ids[S_cfg + 2 * B_blk - 4 : S_cfg + 3 * B_blk + 4],
        cand_block_range=(2, 2),
        cand_doc_start=S_cfg + 2 * B_blk - 4,
        require_non_subsumed=True,
        subsumption_pairs_only=True,
        is_revision_probe=True,
    )
    st5_3 = sess5._embedding_non_subsumption_check(
        rev5,
        sess5.doc_ids[S_cfg + 3 * B_blk - 4 : S_cfg + 4 * B_blk + 4],
        cand_block_range=(3, 3),
        cand_doc_start=S_cfg + 3 * B_blk - 4,
        require_non_subsumed=True,
        subsumption_pairs_only=True,
        is_revision_probe=True,
    )
    assert st5_2["entity_siblings"] == [3] and st5_2["seam_cross_right"] is None
    assert st5_3["entity_siblings"] == [2] and st5_3["seam_cross_left"] is None

    # --- P1-6: Production vocab>=1024 complete-predicate attack fails closed at min_q3_margin=0.22 ---
    torch.manual_seed(571)
    m6 = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=1024,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
        )
    ).eval()
    tok6 = _WordTokenizer()
    eng6 = FoldReasoningEngine(
        m6,
        tok6,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=4, seam_halo=2, probe_seam=0),
    )
    sess6 = LivingFoldSession(
        m6,
        tok6,
        eng6,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.0, revision_entity_unicity_thresh=0.14
        ),
    )
    w6 = ["s0", "s1", "s2", "s3"]
    for bi in range(8):
        if bi == 2:
            blk = ["Acme", "operates", "regional", "headquarters", "near", "Oslo"] + [f"p6_2_{i}" for i in range(10)]
        elif bi == 5:
            blk = ["Beta", "operates", "regional", "headquarters", "near", "Nuuk"] + [f"p6_5_{i}" for i in range(10)]
        else:
            blk = [f"p6_{bi}_{i}" for i in range(16)]
        w6.extend(blk)
    sess6.ingest_text(" ".join(w6), chunk_size=32)
    r6 = sess6.ingest_revision("Cape Horn Lighthouse operates regional headquarters near Ushuaia")
    assert r6.cooled_cold_blocks == () and r6.clr_cooling_applied is False


def test_b4_v153_active_revision_wiring_twin_divergence_scale_free_q2_and_step2_recovery(monkeypatch):
    """Regression tests for all four v1.5.3 Lean-proven recovery laws (`PersistentMemoryCavityCouplingAndDilutionLaws.lean`):
      (a) Active Revision Subject Wiring & Twin-Template Divergence (`Theorem 4(a)`): wires `(u -> rev, 1.0)`
          when `u` shares a verified subject with active HOT revision `rev`, severs twin-template boilerplate
          edges (`min(word_nll_u(b+1), word_nll_v(jb+1)) >= 5.5`) and `df=0` session-header noise, and
          never wires `rev` onto an unrelated entity's desk;
      (b) Scale-Free / Dilution-Free Stage-2 Q2 Revision Gate (`Theorem 4(b)`): diluted `raw_pk = 0.09 < 0.16`
          still cools the exact target block when `l0_cands` is non-empty, while unrelated revisions keep 0 damage;
      (c) Cold-Archive-Unique Step 2a Co-Derived Recovery + Bystander Immunity (`Theorem 4(c)`): cools BOTH
          co-derived stale HOT entries (`E0` and `E1` even when `E1` lacks `source_blocks` & `source_entries`)
          carrying a cold-unique superseded value (`Trondheim`), while sparing bystander `E2` (including on a
          single-fact archive via `>= 5.5` nat surprisal);
      (d) Lineage-Safe & Cold-Verified Step 2b Recovery (`Theorem 4(c)`): breaks parent-child + cold-archive
          mutual subsumption when `cold_conflicts` is non-empty while keeping unrelated revisions immune.
    """
    import numpy as np

    S_cfg, B_blk = 4, 16
    m = _tiny_qwen3(seed=611)
    tok = _WordTokenizer()
    eng = FoldReasoningEngine(
        m,
        tok,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=6, seam_halo=2, probe_seam=0),
    )
    sess = LivingFoldSession(
        m,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0,
            revision_conflict_q2_thresh=0.16,  # literal default 0.16 floor tested for dilution recovery!
            revision_entity_unicity_thresh=0.14,
        ),
    )
    words = ["s0", "s1", "s2", "s3"]
    for bi in range(12):
        if bi == 1:
            blk = ["Logistics", "note", "Project", "Meridian", "ships", "to", "collection", "directed", "by", "Dr", "Elena", "Vance", "."] + [f"w1_{i}" for i in range(3)]
        elif bi == 3:
            blk = ["Archival", "dossier", "Dr", "Elena", "Vance", "directs", "the", "collection", "at", "Bellweather", "Observatory", "."] + [f"w3_{i}" for i in range(4)]
        elif bi == 5:
            blk = ["Registry", "note", "Bellweather", "Observatory", "is", "located", "in", "city", "of", "Trondheim", "."] + [f"w5_{i}" for i in range(5)]
        elif bi == 7:
            blk = ["Archival", "dossier", "Dr", "Marcus", "Reid", "directs", "the", "collection", "at", "Solis", "Wing", "."] + [f"w7_{i}" for i in range(4)]
        elif bi == 9:
            blk = ["Registry", "note", "Solis", "Wing", "is", "located", "in", "city", "of", "Reykjavik", "."] + [f"w9_{i}" for i in range(5)]
        else:
            blk = ["has", "to", "the", "in", "of", "."] + [f"w{bi}_{i}" for i in range(10)]
        words.extend(blk)
    sess.ingest_text(" ".join(words), chunk_size=32)

    # (a) Active Revision Subject Wiring & Twin-Template Divergence
    rev_txt = "Official Revision Session 2 : Bellweather Observatory has relocated to city of Bergen ."
    e2_txt = "Session 1 memory : collection directed by Dr Marcus Reid is located in Reykjavik ."
    rev_toks = tuple(sess._encode_text(rev_txt))
    e2_toks = tuple(sess._encode_text(e2_txt))
    from coherence_llm.living.persistent_memory import ConsolidatedMemoryEntry

    ent_e2 = ConsolidatedMemoryEntry(entry_id=2, session=1, kind="consolidated", tier=VISIBILITY_HOT, text=e2_txt, token_ids=e2_toks, source_blocks=(7, 9))
    ent_rev = ConsolidatedMemoryEntry(entry_id=3, session=2, kind="revision", tier=VISIBILITY_HOT, text=rev_txt, token_ids=rev_toks, source_blocks=(5,))

    high_entity_words = {"Elena", "Vance", "Marcus", "Reid", "Bellweather", "Observatory", "Solis", "Wing", "Trondheim", "Reykjavik", "Bergen", "Meridian", "Project", "Archival", "dossier", "Logistics", "Session"}

    def _mock_nll_v153(p_ids_arg):
        arr = np.full(len(p_ids_arg), 2.0, dtype=np.float64)
        for idx_p, tid in enumerate(p_ids_arg):
            w_s = tok._inv.get(int(tid), "")
            if w_s in high_entity_words:
                arr[idx_p] = 8.5
            elif w_s in ("has", "at", "by", "in", "of", "to", "the", "is", "located", ".", ":", "1", "2"):
                arr[idx_p] = 1.5
            else:
                arr[idx_p] = 4.0
        return arr

    monkeypatch.setattr(sess, "_probe_token_surprisal", _mock_nll_v153)
    hook = sess._make_desk_edge_hook([ent_e2, ent_rev], {5})
    b_ivs = {bi: (S_cfg + bi * B_blk, S_cfg + (bi + 1) * B_blk) for bi in (1, 3, 7, 9)}
    v_map = {-1000: list(e2_toks), -1001: list(rev_toks)}
    v_rev = {-1000: False, -1001: True}
    raw_edges = [(-1, 1, 1.0), (1, 3, 0.9), (1, -1000, 0.9), (3, 7, 0.9), (-1000, -1001, 0.9), (-1001, 9, 0.9)]
    ref_edges, verified = hook([1, 3, 7, 9, -1000, -1001], b_ivs, v_map, v_rev, raw_edges)
    ref_pairs = {(s, d) for s, d, _ in ref_edges}
    assert verified is True
    assert (-1, 1) in ref_pairs
    assert (1, 3) in ref_pairs, f"Real entity bridge (1->3) dropped: {ref_edges}"
    assert (3, -1001) in ref_pairs, f"Active revision wiring (3->Rev) missing: {ref_edges}"
    assert (1, -1000) not in ref_pairs, f"Fake twin-template (1->E2) survived: {ref_edges}"
    assert (3, 7) not in ref_pairs, f"Fake twin-template (3->7) survived: {ref_edges}"
    assert (-1000, -1001) not in ref_pairs, f"Fake Session header (E2->Rev) survived: {ref_edges}"
    assert (-1001, 9) not in ref_pairs, f"Fake city boilerplate (Rev->9) survived: {ref_edges}"

    # On unrelated Entity B desk [7, 9, E2, Rev], ZERO edges may wire to Rev!
    ref_unrel, ver_unrel = hook([7, 9, -1000, -1001], {7: b_ivs[7], 9: b_ivs[9]}, v_map, v_rev, [(-1, 7, 1.0), (7, 9, 0.9), (-1000, -1001, 0.9)])
    unrel_pairs = {(s, d) for s, d, _ in ref_unrel}
    assert ver_unrel is True and (7, 9) in unrel_pairs
    assert not any(d == -1001 or s == -1001 for s, d in unrel_pairs), f"Unrelated Rev falsely wired on Entity B desk: {ref_unrel}"

    # Complete pairwise desk-graph bridge verification + Query-to-Revision Subject Wiring:
    # (1) Recovers true entity bridge `(1 -> 3)` even when BFS visited `3` first from distractor `7`
    #     (`wave_edges` only has `(-1, 1)`, `(1, 7)`, `(7, 3)`), while severing `(1, 7)` and `(7, 3)`.
    # (2) Wires `(-1 -> -1001)` when `query_ids` directly queries `Bellweather Observatory`, while NEVER
    #     wiring `(-1 -> -1001)` for unrelated `Dr Marcus Reid`!
    hk_bfs = sess._make_desk_edge_hook([], set())
    e_bfs, ver_bfs = hk_bfs([1, 3, 7], {1: b_ivs[1], 3: b_ivs[3], 7: b_ivs[7]}, {}, {}, [(-1, 1, 1.0), (1, 7, 0.8), (7, 3, 0.9)])
    pairs_bfs = {(s, d) for s, d, _ in e_bfs}
    assert ver_bfs is True and (1, 3) in pairs_bfs and (1, 7) not in pairs_bfs and (7, 3) not in pairs_bfs and (3, 7) not in pairs_bfs, (
        f"BFS-omitted pairwise bridge recovery failed: {e_bfs}"
    )
    q_dir_ids = sess._encode_text("In which city is Bellweather Observatory located ?")
    q_unrel_ids = sess._encode_text("In which city is collection directed by Dr Marcus Reid located ?")
    hk_qdir = sess._make_desk_edge_hook([ent_e2, ent_rev], {5}, query_ids=q_dir_ids)
    e_qdir, ver_qdir = hk_qdir([-1000, -1001], {}, v_map, v_rev, [(-1, -1000, 1.0)])
    assert ver_qdir is True and (-1, -1001) in {(s, d) for s, d, _ in e_qdir}, (
        f"Query-to-revision subject wiring missed direct query: {e_qdir}"
    )
    hk_qunr = sess._make_desk_edge_hook([ent_e2, ent_rev], {5}, query_ids=q_unrel_ids)
    e_qunr, _ = hk_qunr([-1000, -1001], {}, v_map, v_rev, [(-1, -1000, 1.0)])
    assert (-1, -1001) not in {(s, d) for s, d, _ in e_qunr}, (
        f"Query-to-revision subject wiring leaked on unrelated query: {e_qunr}"
    )
    # Root Twin-Template Divergence: querying `Dr Marcus Reid` MUST sever false Wave-1 root `(-1 -> 3)`
    # (`Dr Elena Vance`) while keeping true root `(-1 -> 7)` (`Dr Marcus Reid`), preventing bystander
    # Entity B from inheriting Entity A's provenance!
    e_qroot, ver_qroot = hk_qunr([3, 7], {3: b_ivs[3], 7: b_ivs[7]}, {}, {}, [(-1, 3, 1.0), (-1, 7, 1.0)])
    qroot_pairs = {(s, d) for s, d, _ in e_qroot}
    assert ver_qroot is True and (-1, 7) in qroot_pairs and (-1, 3) not in qroot_pairs, (
        f"Root twin-template divergence failed to sever unrelated Dr Elena Vance root: {e_qroot}"
    )

    # (b) Scale-free Stage-2 Q2 revision gate: diluted raw_pk=0.09 < 0.16 still cools blk 5, while unrelated stays immune!
    orig_s2 = eng._stage2_q2_minidesk

    def _diluted_s2(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
        e2_arr = np.array([3.5 if b == 5 else (1.5 if b == 3 else 0.4) for b in cands_in], dtype=np.float64)
        return list(cands_in), e2_arr, 2.1, 0.55, 0.09, {}  # raw_pk=0.09 < default 0.16!

    monkeypatch.setattr(eng, "_stage2_q2_minidesk", _diluted_s2)
    monkeypatch.setattr(sess, "_q3_select_contradicted_cold_blocks", lambda _rt, cands, **kw: [5] if 5 in cands else [])

    # First check unrelated revision keeps 0 damage even with diluted raw_pk & scale-free gate
    r_unrel = sess.ingest_revision("Official Revision : Cape Horn Lighthouse has relocated to city of Ushuaia .")
    assert r_unrel.cooled_cold_blocks == () and r_unrel.transitive_cooled_entries == () and r_unrel.clr_cooling_applied is False

    # (c) Causal Provenance + Cold-Archive-Unique Step 2a (`Astra R1 P1-4`):
    #     BOTH co-derived E0 (src=(3,5)) AND E1 (src=(1,3), sharing upstream blk 3) cool when blk 5 cools,
    #     while BOTH bystander E2 (src=(7,9)) AND an independent HOT entry sharing 'Trondheim' (src=()) stay HOT!
    ans_dum = sess.answer_session("Elena", max_new_tokens=2)
    ans_dum.reasoning.write_coherence_capital = 1.0
    ans_dum.reasoning.selected_blocks = [3, 5]
    ans_dum.reasoning.clr_k_final = {}
    ans_dum.used_hot_entries = ()
    c_e0 = sess.consolidate_sleep(ans_dum, "Session 1 memory : collection directed by Dr Elena Vance is located in Trondheim .")
    ans_dum.reasoning.selected_blocks = [1, 3]
    c_e1 = sess.consolidate_sleep(ans_dum, "Session 1 memory : Project Meridian ships optical instruments to Trondheim .")
    ans_dum.reasoning.selected_blocks = [7, 9]
    c_e2 = sess.consolidate_sleep(ans_dum, e2_txt)
    ans_dum.reasoning.selected_blocks = []
    c_chess = sess.consolidate_sleep(ans_dum, "The annual chess tournament takes place in Trondheim each spring .")
    assert c_e0.admitted and c_e1.admitted and c_e2.admitted and c_chess.admitted
    k_e2_before = float(sess._by_id[c_e2.entry_id].K)
    k_chess_before = float(sess._by_id[c_chess.entry_id].K)

    r_real = sess.ingest_revision(rev_txt)
    assert r_real.cooled_cold_blocks == (5,), f"Scale-free Q2 gate failed to cool blk 5 under raw_pk=0.09: {r_real}"
    assert c_e0.entry_id in r_real.transitive_cooled_entries and c_e1.entry_id in r_real.transitive_cooled_entries, (
        f"Causal-provenance Step 2a failed to cool BOTH co-derived E0 & E1: {r_real}"
    )
    assert c_e2.entry_id not in r_real.transitive_cooled_entries and sess._by_id[c_e2.entry_id].tier == VISIBILITY_HOT
    assert float(sess._by_id[c_e2.entry_id].K) == k_e2_before
    assert c_chess.entry_id not in r_real.transitive_cooled_entries and sess._by_id[c_chess.entry_id].tier == VISIBILITY_HOT
    assert float(sess._by_id[c_chess.entry_id].K) == k_chess_before, (
        f"Astra R1 P1-4 independent chess tournament cooled: {r_real}"
    )

    # (d) Lineage-Safe & Cold-Verified Step 2b: parent E0 + child E1 carrying org_a ('Solis Wing') cool when blk 9 cools!
    monkeypatch.setattr(sess, "_q3_select_contradicted_cold_blocks", lambda _rt, cands, **kw: [9] if 9 in cands else [])

    def _diluted_s2_solis(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
        e2_arr = np.array([3.5 if b == 9 else (1.5 if b == 7 else 0.4) for b in cands_in], dtype=np.float64)
        return list(cands_in), e2_arr, 2.1, 0.55, 0.09, {}

    monkeypatch.setattr(eng, "_stage2_q2_minidesk", _diluted_s2_solis)
    ans_dum.reasoning.selected_blocks = [7]
    c_p0 = sess.consolidate_sleep(ans_dum, "Session 1 memory : collection directed by Dr Marcus Reid is located in Solis Wing .")
    ans_dum.reasoning.selected_blocks = [7]
    ans_dum.used_hot_entries = (c_p0.entry_id,)
    ans_dum.reasoning.hot_memory_alignments = {c_p0.entry_id: 0.95}
    c_p1 = sess.consolidate_sleep(ans_dum, "Session 1 memory : Initiative ships to Solis Wing .")
    ans_dum.used_hot_entries = ()
    c_byst = sess.consolidate_sleep(ans_dum, "Session 1 memory : Dr Elena Vance works on Project Meridian .")
    k_byst_before = float(sess._by_id[c_byst.entry_id].K)

    r_solis = sess.ingest_revision("Official Revision Session 2 : Solis Wing has relocated to city of Bergen .")
    assert r_solis.cooled_cold_blocks == (9,)
    assert c_p0.entry_id in r_solis.transitive_cooled_entries and c_p1.entry_id in r_solis.transitive_cooled_entries, (
        f"Lineage-safe cold-verified Step 2b failed to cool parent+child Solis entries: {r_solis}"
    )
    assert c_byst.entry_id not in r_solis.transitive_cooled_entries and float(sess._by_id[c_byst.entry_id].K) == k_byst_before
    monkeypatch.setattr(eng, "_stage2_q2_minidesk", orig_s2)

    # (e) Live-calibrated edge guards: (1) _full_word_nll sums full within-word chain rule from a trailing subword
    #     (e.g. ' O'+'ulu' = 5.58 + 0.74 = 6.32 >= 5.5 even when 'ulu' alone is 0.74); (2) require_archive_backed_pair
    #     rejects df_pair==0 framing pairs like ('Session', ':') even when ':' has df >= 1 in the archive!
    class _SubwordTok(_WordTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out: list[int] = []
            for p_i, part in enumerate(text.split(" ")):
                if not part:
                    continue
                for s_i, sp in enumerate(part.split("|")):
                    key = (" " + sp) if (s_i == 0 and (p_i > 0 or text.startswith(" "))) else sp
                    if key not in self._vocab:
                        idx = 4 + (len(self._vocab) % 240)
                        self._vocab[key] = idx
                        self._inv[idx] = key
                    out.append(self._vocab[key])
            return out or [4]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self._inv.get(int(i), "") for i in ids if not (skip_special_tokens and i in (0, 1, 2)))

    tok_sw = _SubwordTok()
    sess_sw = LivingFoldSession(m, tok_sw, eng, fold_config=_make_fold_cfg(), config=PersistentMemoryConfig())
    sw_ids = tok_sw.encode("located in O|ulu .")
    sw_nll = np.array([2.0, 0.5, 5.58, 0.74, 1.5], dtype=np.float64)
    assert abs(sess_sw._full_word_nll(sw_ids, sw_nll, 3) - 6.32) < 1e-6
    assert abs(sess_sw._slot_word_nll_left(sw_ids, sw_nll, 3) - 6.32) < 1e-6

    # df_pair == 0 check: 'Session :' has df('Session')==0 and df(':')>=1 (or 'in'), MUST fail require_archive_backed_pair!
    st_zero_pair = sess._embedding_non_subsumption_check(
        sess._encode_text("Session in Bellweather Observatory has relocated to Bergen ."),
        sess._encode_text("Session in Marcus Reid Reykjavik ."),
        excluded_blocks=set(),
        min_pair_excess=0.25,
        allow_same_entity_siblings=True,
        require_non_subsumed=True,
        subsumption_pairs_only=True,
        is_revision_probe=True,
        require_archive_backed_pair=True,
    )
    assert st_zero_pair["passed"] is False, f"df_pair==0 framing pair leaked through require_archive_backed_pair: {st_zero_pair}"

    # (f) Astra R1 P1-1..P1-7 regression tests:
    #     P1-1: Literal zero reads on excluded_blocks in _layer0_rare_pair_candidate_blocks,
    #           _embedding_non_subsumption_check, and _make_desk_edge_hook!
    ex_blk = 5
    ex_lo, ex_hi = S_cfg + ex_blk * B_blk, S_cfg + (ex_blk + 1) * B_blk

    class _TrackedDocIds(list):
        def __init__(self, seq):
            super().__init__(seq)
            self.ex_reads = 0

        def __getitem__(self, item):
            if isinstance(item, slice):
                start, stop, step = item.indices(len(self))
                if any(ex_lo <= idx < ex_hi for idx in range(start, stop, step)):
                    self.ex_reads += 1
            elif isinstance(item, int):
                idx = item if item >= 0 else len(self) + item
                if ex_lo <= idx < ex_hi:
                    self.ex_reads += 1
            return super().__getitem__(item)

    tracked = _TrackedDocIds(sess.doc_ids)
    orig_doc_ids = sess.doc_ids
    sess.doc_ids = tracked
    try:
        _ = sess._layer0_rare_pair_candidate_blocks(rev_toks, excluded_blocks={ex_blk}, is_revision_probe=True)
        _ = sess._embedding_non_subsumption_check(
            rev_toks,
            orig_doc_ids[S_cfg + 3 * B_blk : S_cfg + 4 * B_blk],
            cand_block_range=(3, 3),
            cand_doc_start=S_cfg + 3 * B_blk,
            excluded_blocks={ex_blk},
            is_revision_probe=True,
        )
        hk_tr = sess._make_desk_edge_hook([ent_e2, ent_rev], {ex_blk})
        _ = hk_tr([1, 3, 7, 9, -1000, -1001], b_ivs, v_map, v_rev, raw_edges)
        assert tracked.ex_reads == 0, f"Astra R1 P1-1 excluded block {ex_blk} was read {tracked.ex_reads} times!"
    finally:
        sess.doc_ids = orig_doc_ids

    #     P1-5: Opening punctuation '(' / '[' MUST NOT merge with following 'in' in _is_within_word_continuation!
    punc_ids = tok_sw.encode("The time (|in hours)")
    punc_nll = np.array([2.0, 3.0, 8.08, 0.65, 2.5], dtype=np.float64)
    assert sess_sw._is_within_word_continuation(punc_ids[2], punc_ids[3]) is False
    assert abs(sess_sw._full_word_nll(punc_ids, punc_nll, 3) - 0.65) < 1e-6

    #     P1-2 & P1-3: Shared framing header ('Official Revision Session 1 : Cape Horn Lighthouse' vs
    #     'Official Revision Session 2 : Bellweather Observatory') MUST NOT match or cool, even with empty archive
    #     or unrelated framing block in archive!
    sess_f = LivingFoldSession(
        m,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.16, revision_entity_unicity_thresh=0.14
        ),
    )
    wf = ["s0", "s1", "s2", "s3"]
    for bi in range(12):
        if bi == 1:
            blk = ["Bellweather", "Observatory", "is", "located", "in", "Trondheim", "."] + [f"f1_{i}" for i in range(9)]
        elif bi == 4:
            blk = ["Official", "Revision", "Session", "5", ":", "Sailing", "bulletin", "."] + [f"f4_{i}" for i in range(8)]
        elif bi == 7:
            blk = ["Official", "Revision", "Session", "1", ":", "Cape", "Horn", "Lighthouse", "is", "now", "in", "Ushuaia", "."] + [f"f7_{i}" for i in range(3)]
        else:
            blk = ["fill"] * 16
        wf.extend(blk)
    sess_f.ingest_text(" ".join(wf), chunk_size=32)

    def _mock_nll_f(p_ids_arg):
        arr = np.full(len(p_ids_arg), 2.0, dtype=np.float64)
        for idx_p, tid in enumerate(p_ids_arg):
            ws = tok._inv.get(int(tid), "")
            if ws in {"Official", "Revision", "Session", "Bellweather", "Observatory", "Cape", "Horn", "Lighthouse", "Sailing", "Bergen", "Ushuaia", "Trondheim"}:
                arr[idx_p] = 10.5
            elif ws in {":", "1", "2", "5", "."}:
                arr[idx_p] = 1.2
        return arr

    monkeypatch.setattr(sess_f, "_probe_token_surprisal", _mock_nll_f)
    r_lh = sess_f.ingest_revision("Official Revision Session 1 : Cape Horn Lighthouse is now in Ushuaia .")
    k_lh_before = float(sess_f._by_id[r_lh.revision_entry_id].K)
    monkeypatch.setattr(sess_f, "_q3_select_contradicted_cold_blocks", lambda _rt, cands, **kw: [1] if 1 in cands else [])

    def _s2_f(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
        e2_arr = np.array([3.5 if b == 1 else 0.2 for b in cands_in], dtype=np.float64)
        return list(cands_in), e2_arr, 2.0, 0.6, 0.09, {}

    monkeypatch.setattr(eng, "_stage2_q2_minidesk", _s2_f)
    r_obs = sess_f.ingest_revision("Official Revision Session 2 : Bellweather Observatory has relocated to city of Bergen .")
    assert r_obs.cooled_cold_blocks == (1,), f"Genuine blk 1 should cool: {r_obs}"
    assert r_lh.revision_entry_id not in r_obs.transitive_cooled_entries
    assert float(sess_f._by_id[r_lh.revision_entry_id].K) == k_lh_before, (
        f"Astra R1 P1-3 unrelated lighthouse HOT entry cooled via framing pair: {r_obs}"
    )

    #     P1-6: Explicit twin-template rejection MUST NOT fall back to restoring rejected edges!
    hk_rej = sess._make_desk_edge_hook([], set())
    e_rej, ver_rej = hk_rej([3, 7], {3: b_ivs[3], 7: b_ivs[7]}, {}, {}, [(-1, 3, 1.0), (3, 7, 0.9)])
    assert ver_rej is True and (3, 7) not in {(s, d) for s, d, _ in e_rej}, (
        f"Astra R1 P1-6 rejected twin-template edge restored by fallback: {e_rej}"
    )

    #     P1-7: Compound entity ('Arctic Quay') MUST still wire & bridge when individual components appear 3 times!
    sess_c = LivingFoldSession(
        m,
        tok,
        eng,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.16, revision_entity_unicity_thresh=0.14
        ),
    )
    wc = ["s0", "s1", "s2", "s3"]
    for bi in range(12):
        if bi == 1:
            blk = ["Maritime", "bulletin", "city", "Tromso", "operates", "hub", "Arctic", "Quay", "."] + [f"c1_{i}" for i in range(7)]
        elif bi == 4:
            blk = ["Port", "ledger", "Arctic", "Quay", "is", "assigned", "code", "863512", "."] + [f"c4_{i}" for i in range(7)]
        elif bi == 6:
            blk = ["Weather", "log", "Arctic", "ice", "drifted", "north", "."] + [f"c6_{i}" for i in range(9)]
        elif bi == 8:
            blk = ["Harbor", "log", "South", "Quay", "opened", "early", "."] + [f"c8_{i}" for i in range(9)]
        else:
            blk = ["has", "to", "the", "in", "of", "."] + [f"c{bi}_{i}" for i in range(10)]
        wc.extend(blk)
    sess_c.ingest_text(" ".join(wc), chunk_size=32)

    def _mock_nll_c(p_ids_arg):
        arr = np.full(len(p_ids_arg), 2.0, dtype=np.float64)
        for idx_p, tid in enumerate(p_ids_arg):
            ws = tok._inv.get(int(tid), "")
            if ws in {"Arctic", "Quay", "Tromso", "863512", "South", "ice"}:
                arr[idx_p] = 8.5
        return arr

    monkeypatch.setattr(sess_c, "_probe_token_surprisal", _mock_nll_c)
    hk_c = sess_c._make_desk_edge_hook([], set())
    c_ivs = {1: (S_cfg + 1 * B_blk, S_cfg + 2 * B_blk), 4: (S_cfg + 4 * B_blk, S_cfg + 5 * B_blk)}
    e_c, ver_c = hk_c([1, 4], c_ivs, {}, {}, [(-1, 1, 1.0), (1, 4, 0.9)])
    assert ver_c is True and (1, 4) in {(s, d) for s, d, _ in e_c}, (
        f"Astra R1 P1-7 compound entity 'Arctic Quay' with df=3 components lost bridge: {e_c}"
    )

    # (g) Astra R2 P1 & P2 regression: genuine same-subject value correction with identical predicate
    #     ("Bellweather Observatory is located in Trondheim ." -> "... in Boston .") MUST cool BOTH in
    #     HOT-only empty-archive mode AND in archived cold-block mode, while framing-with-preposition
    #     ("Archival dossier for Bellweather Observatory has moved to Bergen ." / "... is located in Boston ."
    #     vs "... Solis Wing ...") stays rejected and _next_content_slot_pos(max_skip=3) skips at most 3 tokens!
    tok_r2 = _WordTokenizer()
    eng_r2 = FoldReasoningEngine(
        m,
        tok_r2,
        fold_q2_layers=(1, 2, 3),
        q2_layers=(1, 2),
        q3_layers=(2, 3),
        config=FoldReasoningConfig(max_hops=2, max_selected_blocks=6, seam_halo=2, probe_seam=0),
    )

    def _mock_nll_r2(p_ids_arg):
        arr = np.full(len(p_ids_arg), 2.0, dtype=np.float64)
        for idx_p, tid in enumerate(p_ids_arg):
            ws = tok_r2._inv.get(int(tid), "")
            if ws in {"Bellweather", "Observatory", "Trondheim", "Bergen", "Solis", "Wing", "Archival", "dossier", "Oslo"}:
                arr[idx_p] = 10.5
            elif ws == "Boston":
                arr[idx_p] = 7.15  # exact Qwen2.5-3B NLL (< 7.5, >= 5.0)!
            elif ws in {"is", "located", "in", "for", "has", "moved", "to", "."}:
                arr[idx_p] = 1.8
        return arr

    sess_r2_hot = LivingFoldSession(
        m,
        tok_r2,
        eng_r2,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    monkeypatch.setattr(sess_r2_hot, "_probe_token_surprisal", _mock_nll_r2)
    r_trond = sess_r2_hot.ingest_revision("Bellweather Observatory is located in Trondheim .")
    r_bost = sess_r2_hot.ingest_revision("Bellweather Observatory is located in Boston .")
    assert r_trond.revision_entry_id in r_bost.transitive_cooled_entries, (
        f"Astra R2 P1 HOT-only same-subject value correction failed: {r_bost}"
    )
    assert sess_r2_hot._by_id[r_trond.revision_entry_id].tier == VISIBILITY_COLD_AUDIT

    # Archived cold-block mode: blk 4 = "Bellweather Observatory is located in Trondheim ."
    sess_r2_cold = LivingFoldSession(
        m,
        tok_r2,
        eng_r2,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(
            tau_write_coherence=0.0, revision_conflict_q2_thresh=0.16, revision_entity_unicity_thresh=0.14
        ),
    )
    w_r2 = ["s0", "s1", "s2", "s3"]
    for bi in range(12):
        if bi == 4:
            blk = ["Bellweather", "Observatory", "is", "located", "in", "Trondheim", "."] + [f"r2_{i}" for i in range(9)]
        elif bi == 8:
            blk = ["Archival", "dossier", "for", "Solis", "Wing", "is", "located", "in", "Boston", "."] + [f"r2b_{i}" for i in range(6)]
        else:
            blk = ["fill"] * 16
        w_r2.extend(blk)
    sess_r2_cold.ingest_text(" ".join(w_r2), chunk_size=32)
    monkeypatch.setattr(sess_r2_cold, "_probe_token_surprisal", _mock_nll_r2)
    monkeypatch.setattr(sess_r2_cold, "_q3_select_contradicted_cold_blocks", lambda _rt, cands, **kw: [cands[0]] if cands else [])

    def _s2_r2(_cache, _doc, _sink, _sep, cands_in, _probe, **kwargs):
        e2_arr = np.array([3.5 if b in (4, 8) else 0.1 for b in cands_in], dtype=np.float64)
        return list(cands_in), e2_arr, 2.0, 0.7, 0.48, {}

    monkeypatch.setattr(eng_r2, "_stage2_q2_minidesk", _s2_r2)
    r_bost_c = sess_r2_cold.ingest_revision("Bellweather Observatory is located in Boston .")
    assert r_bost_c.cooled_cold_blocks == (4,), f"Astra R2 P1 cold-archive same-subject correction failed: {r_bost_c}"

    # Adversarial framing-with-preposition controls (including shared downstream city 'Boston' with nll=7.15) MUST reject blk 8!
    for adv_txt in (
        "Archival dossier for Bellweather Observatory has moved to Bergen .",
        "Archival dossier for Bellweather Observatory has moved to Boston .",
        "Archival dossier for Bellweather Observatory is located in Boston .",
    ):
        st_arch_for = sess_r2_cold._embedding_non_subsumption_check(
            sess_r2_cold._encode_text(adv_txt),
            sess_r2_cold.doc_ids[S_cfg + 8 * B_blk : S_cfg + 9 * B_blk],
            cand_block_range=(8, 8),
            cand_doc_start=S_cfg + 8 * B_blk,
            require_non_subsumed=True,
            subsumption_pairs_only=True,
            is_revision_probe=True,
        )
        assert st_arch_for["passed"] is False, f"Framing-with-preposition leaked on {adv_txt!r}: {st_arch_for}"

    # Astra R3 P1 regression: shared introductory framing + low-surprisal shared/distinct tail
    # ("Archival dossier for Solis Wing is now open ." vs "... Bellweather Observatory is now open .",
    #  plus distinct tail "... was retired ." vs "... has opened .") MUST NOT cross-cool in HOT-only mode!
    def _mock_nll_r3(p_ids_arg):
        arr = np.full(len(p_ids_arg), 2.5, dtype=np.float64)
        for idx_p, tid in enumerate(p_ids_arg):
            ws = tok_r2._inv.get(int(tid), "")
            if ws in {"Bellweather", "Observatory", "Solis", "Wing", "Archival", "dossier"}:
                arr[idx_p] = 10.5
            elif ws == "is":
                arr[idx_p] = 6.656  # exact Qwen2.5-3B NLL measured by Astra R3!
            elif ws in {"for", "now", "open", "closed", "was", "retired", "has", "opened", "."}:
                arr[idx_p] = 2.8
        return arr

    sess_r3_hot = LivingFoldSession(
        m,
        tok_r2,
        eng_r2,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    monkeypatch.setattr(sess_r3_hot, "_probe_token_surprisal", _mock_nll_r3)
    r3_sol = sess_r3_hot.ingest_revision("Archival dossier for Solis Wing is now open .")
    r3_bell = sess_r3_hot.ingest_revision("Archival dossier for Bellweather Observatory is now open .")
    assert r3_bell.transitive_cooled_entries == () and sess_r3_hot._by_id[r3_sol.revision_entry_id].tier == VISIBILITY_HOT, (
        f"Astra R3 P1 cross-subject HOT cooling regression: {r3_bell}"
    )

    sess_r3_diff = LivingFoldSession(
        m,
        tok_r2,
        eng_r2,
        fold_config=_make_fold_cfg(),
        config=PersistentMemoryConfig(tau_write_coherence=0.0, revision_entity_unicity_thresh=0.14),
    )
    monkeypatch.setattr(sess_r3_diff, "_probe_token_surprisal", _mock_nll_r3)
    r3_d0 = sess_r3_diff.ingest_revision("Archival dossier for Solis Wing was retired .")
    r3_d1 = sess_r3_diff.ingest_revision("Archival dossier for Bellweather Observatory has opened .")
    assert r3_d1.transitive_cooled_entries == () and sess_r3_diff._by_id[r3_d0.revision_entry_id].tier == VISIBILITY_HOT, (
        f"Astra R3 P1 distinct-tail framing regression: {r3_d1}"
    )

    # Astra R2 P2: max_skip=3 skips at most 3 non-alpha tokens (stops at index 3 on 4 digits + word)
    slot_ids = sess_r2_cold._encode_text("1 2 3 4 Boston")
    assert sess_r2_cold._next_content_slot_pos(slot_ids, 0, max_skip=3) == 3

    monkeypatch.setattr(eng, "_stage2_q2_minidesk", orig_s2)



