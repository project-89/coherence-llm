"""Verification tests for the local radical-honesty Fold-KV demos and committed Apple Silicon receipts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
import torch.nn as nn

from coherence_llm.memory.hooks import _apply_norm_tensor as hooks_apply_norm_tensor
from coherence_llm.memory.monoid_fold import _apply_norm_tensor as monoid_apply_norm_tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = REPO_ROOT / "examples" / "demo_5min_fold_kv.py"
RECEIPT_3B_PATH = REPO_ROOT / "results" / "demo_5min_local_qwen25_3b.json"
RECEIPT_1M_PATH = REPO_ROOT / "results" / "llamacpp_fold_1m_apple_silicon.json"
RECEIPT_PG19_1M_PATH = REPO_ROOT / "results" / "llamacpp_fold_pg19_ppl_1m_apple_silicon.json"
RECEIPT_FAIR_QUEST_PATH = REPO_ROOT / "results" / "fair_fp16_quest_vs_ir_apple_silicon.json"
RECEIPT_SEAM_PATH = REPO_ROOT / "results" / "diag_multikey_seam_qwen25_7b.json"
RECEIPT_ADAPTIVE_PATH = REPO_ROOT / "results" / "diag_adaptive_envelope_apple_silicon.json"
RECEIPT_RULER_PATH = REPO_ROOT / "results" / "honest_ruler_qwen25_7b_v04_before_after_apple_silicon.json"
RECEIPT_WAVEFRONT_VT_PATH = REPO_ROOT / "results" / "ruler_vt_wavefront_qwen25_7b_apple_silicon.json"
RECEIPT_EXT_16K_PATH = REPO_ROOT / "results" / "ruler_extended_prod_qwen3_1p7b_base_16k_t4.json"
RECEIPT_BEYOND_64K_PATH = REPO_ROOT / "results" / "ruler_beyond_native_niah_32k_64k_qwen3_1p7b_t4.json"
RECEIPT_V05_16K_PATH = REPO_ROOT / "results" / "ruler_v05_triton_dense2_16k_qwen3_1p7b.json"
RECEIPT_V05_131K_PATH = REPO_ROOT / "results" / "ruler_v05_triton_beyond_native_32k_131k_qwen3_1p7b.json"
RECEIPT_V051_16K_PATH = REPO_ROOT / "results" / "ruler_v051_autodense_adapt48_16k_qwen3_1p7b.json"
RECEIPT_V051_131K_PATH = REPO_ROOT / "results" / "ruler_v051_dense2_adapt48_131k_qwen3_1p7b.json"
RECEIPT_7B_PATH = REPO_ROOT / "results" / "full_stack_7b_apple_silicon.json"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("demo_5min_fold_kv", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_5min_dry_run_tiny_passes() -> None:
    mod = _load_demo_module()
    assert mod.main(["--dry-run-tiny"]) == 0


def test_demo_5min_committed_receipt_integrity() -> None:
    assert RECEIPT_3B_PATH.exists(), f"Missing committed local demo receipt: {RECEIPT_3B_PATH}"
    data = json.loads(RECEIPT_3B_PATH.read_text())
    rows = data["rows"]
    assert len(rows) == 3

    bins = []
    for row in rows:
        assert row["native"]["hit"] is True
        assert row["monoid_lossy"]["hit"] is False
        assert row["fold_reversible"]["hit"] is True

        f = row["fold_reversible"]
        assert abs(f["whole_cache_mib"] - (f["hot_total_mib"] + f["cold_packed_mib"])) <= 0.02
        assert f["hot_compression_ratio"] > f["whole_cache_compression_ratio"] > 1.0
        bins.append(row["monoid_lossy"]["n_live_bins"])

    assert bins == [4, 5, 6]


def test_llamacpp_1m_and_full_stack_7b_receipts_integrity() -> None:
    assert RECEIPT_1M_PATH.exists(), f"Missing 1M receipt: {RECEIPT_1M_PATH}"
    d1m = json.loads(RECEIPT_1M_PATH.read_text())
    fold_rows = [r for r in d1m["throughput_sweep"] if r["arm"] == "fold_kv"]
    assert fold_rows[-1]["length"] == 1048576
    assert fold_rows[-1]["returncode"] == 0
    assert fold_rows[-1]["popcount_ok"] is True
    assert fold_rows[-1]["final_bins"] == 12
    assert fold_rows[-1]["fold_kv_cells"] == 3072

    needles = d1m["needle_sweep"]
    lossy = [n for n in needles if n["arm_label"] == "fold_lossy"]
    unfold = [n for n in needles if n["arm_label"] == "fold_unfold"]
    assert len(lossy) == 3 and all(not n["exact"] for n in lossy)
    assert len(unfold) == 3 and all(n["exact"] for n in unfold)
    assert unfold[-1]["dist"] == 131072

    assert RECEIPT_7B_PATH.exists(), f"Missing 7B full-stack receipt: {RECEIPT_7B_PATH}"
    d7 = json.loads(RECEIPT_7B_PATH.read_text())
    assert d7["params_after"] < d7["params_before"]
    assert d7["structural_stack"]["tuning_fork_o_proj_err_after"] < d7["structural_stack"]["tuning_fork_o_proj_err_before"]
    assert d7["living_cache_roundtrip"]["roundtrip_ok"] is True

    assert RECEIPT_PG19_1M_PATH.exists(), f"Missing PG-19 1M PPL receipt: {RECEIPT_PG19_1M_PATH}"
    dpg = json.loads(RECEIPT_PG19_1M_PATH.read_text())
    fold_pg = [r for r in dpg["ppl_sweep"] if r["arm"] == "fold_kv"]
    assert fold_pg[-1]["length"] == 1048576
    assert fold_pg[-1]["returncode"] == 0
    assert fold_pg[-1]["tf_finite"] == "256/256"
    assert fold_pg[-1]["nonfinite"] == 0
    assert fold_pg[-1]["popcount_ok"] is True
    assert fold_pg[-1]["final_bins"] == 12

    assert RECEIPT_FAIR_QUEST_PATH.exists(), f"Missing Fair FP16 Quest receipt: {RECEIPT_FAIR_QUEST_PATH}"
    dfq = json.loads(RECEIPT_FAIR_QUEST_PATH.read_text())
    assert set(dfq["models"].keys()) == {"allenai/OLMo-2-1124-7B", "Qwen/Qwen2.5-7B"}
    for model_id, mdata in dfq["models"].items():
        arms = mdata["arms"]
        assert arms["exact_full_kv"]["exact_hits"] == 16, f"Ceiling failed on {model_id}"
        assert arms["window_only_k0"]["exact_hits"] == 0, f"Leakage detected on {model_id}"
        assert arms["quest_fp16_per_head"]["meta_bytes_per_head_block"] == 512
        assert arms["ir_centroid_4bit"]["meta_bytes_per_head_block"] < 60

    assert RECEIPT_ADAPTIVE_PATH.exists(), f"Missing adaptive envelope receipt: {RECEIPT_ADAPTIVE_PATH}"
    dad = json.loads(RECEIPT_ADAPTIVE_PATH.read_text())
    qwen_ad = dad["models"]["Qwen/Qwen2.5-7B"]["arms"]
    assert qwen_ad["exact_full_kv"]["hits"] == 8
    assert qwen_ad["window_only_k0"]["hits"] == 0
    assert qwen_ad["ir_adaptive_q4_third_halo"]["hits"] > qwen_ad["ir_centroid_4bit_k8"]["hits"]
    assert qwen_ad["ir_adaptive_q4_third_halo"]["smaller_than_fp16_quest"] > 6.5

    assert RECEIPT_RULER_PATH.exists(), f"Missing Honest RULER receipt: {RECEIPT_RULER_PATH}"
    dr = json.loads(RECEIPT_RULER_PATH.read_text())
    expected_tasks = {"niah_single", "niah_multikey", "niah_multivalue", "vt_multihop", "cwe_aggregation", "qa_multidoc"}
    assert set(dr["tasks"].keys()) == expected_tasks
    for tname, tdata in dr["tasks"].items():
        assert tdata["window_only_k0"]["mean_recall"] == 0.0, f"Leakage in RULER {tname}"
        assert tdata["monoid_lossy_off"]["mean_recall"] == 0.0, f"Unexpected lossy hit in RULER {tname}"
    for tname in ("niah_single", "niah_multikey", "niah_multivalue", "qa_multidoc"):
        assert dr["tasks"][tname]["foldkv_v04_adaptive_k16"]["mean_recall"] == 1.0

    assert RECEIPT_WAVEFRONT_VT_PATH.exists(), f"Missing Wavefront VT receipt: {RECEIPT_WAVEFRONT_VT_PATH}"
    dwf = json.loads(RECEIPT_WAVEFRONT_VT_PATH.read_text())
    wf_arms = dwf["arms"]
    assert wf_arms["window_only_k0"]["mean_recall"] == 0.0
    assert wf_arms["wavefront_clean_desk_b32"]["mean_recall"] > wf_arms["quest_fp16_k8"]["mean_recall"]
    assert wf_arms["wavefront_clean_desk_b32"]["mean_recall"] > wf_arms["foldkv_v04_adaptive_k16"]["mean_recall"]
    assert wf_arms["wavefront_clean_desk_b32"]["mean_clean_desk_compression"] > 10.0
    assert len(dwf["band_discovery"]["q2_layers"]) >= 2

    assert RECEIPT_EXT_16K_PATH.exists(), f"Missing 16K extended prod receipt: {RECEIPT_EXT_16K_PATH}"
    d16 = json.loads(RECEIPT_EXT_16K_PATH.read_text())
    assert d16["corpus_source"] == "real_file" and len(d16["corpus_sha256"]) == 64
    assert d16["max_position_embeddings"] == 32768
    l16 = d16["by_length"]["16384"]
    assert l16["hist_len"] == 16384
    for tname, arms in l16["tasks"].items():
        assert arms["window_only_k0"]["mean_recall"] == 0.0, f"Leakage in 16K {tname}"
        for arm_res in arms.values():
            for tr in arm_res["trials"]:
                assert tr["hist_len"] == 16384
    ms16 = l16["macro_summary"]
    assert ms16["foldkv_prod_v04_lab_k16"]["macro_all_tasks"] > ms16["quest_fp16_matched_k24"]["macro_all_tasks"]
    assert ms16["foldkv_prod_v04_lab_k16"]["peak_vram_mib"] < ms16["quest_fp16_matched_k24"]["peak_vram_mib"]

    assert RECEIPT_BEYOND_64K_PATH.exists(), f"Missing 32K-65K beyond-native receipt: {RECEIPT_BEYOND_64K_PATH}"
    d64 = json.loads(RECEIPT_BEYOND_64K_PATH.read_text())
    assert d64["corpus_source"] == "real_file" and d64["corpus_sha256"] == d16["corpus_sha256"]
    assert set(d64["by_length"].keys()) == {"32768", "49152", "65536"}
    for L_str in ("32768", "49152", "65536"):
        ent = d64["by_length"][L_str]
        niah = ent["tasks"]["niah_single"]
        assert niah["window_only_k0"]["mean_recall"] == 0.0
        for arm_res in niah.values():
            for tr in arm_res["trials"]:
                assert tr["hist_len"] == int(L_str)
    for L_str in ("49152", "65536"):
        niah = d64["by_length"][L_str]["tasks"]["niah_single"]
        assert niah["quest_fp16_published_k16"]["oom"] is True
        assert niah["quest_fp16_matched_k24"]["oom"] is True
        assert niah["foldkv_prod_v04_lab_k16"]["oom"] is False
        assert niah["foldkv_prod_v04_rebased_k16"]["oom"] is False
    reb65 = d64["by_length"]["65536"]["tasks"]["niah_single"]["foldkv_prod_v04_rebased_k16"]
    assert reb65["mean_recall"] == 1.0 and reb65["exact_trials"] == 2
    assert reb65["last_memory_stats"]["whole_cache_compression_ratio"] > 4.0

    assert RECEIPT_V05_16K_PATH.exists(), f"Missing v0.5 16K receipt: {RECEIPT_V05_16K_PATH}"
    dv16 = json.loads(RECEIPT_V05_16K_PATH.read_text())
    assert dv16["corpus_source"] == "real_file" and dv16["corpus_sha256"] == d16["corpus_sha256"]
    v16_entry = dv16["by_length"]["16384"]
    assert v16_entry["macro_summary"]["foldkv_prod_v05_dense2_rebased_k16"]["macro_all_tasks"] == 0.5
    assert v16_entry["macro_summary"]["foldkv_prod_v05_dense2_lab_k16"]["macro_all_tasks"] == 0.5
    qa_d2 = v16_entry["tasks"]["qa_multidoc"]["foldkv_prod_v05_dense2_rebased_k16"]
    assert qa_d2["mean_recall"] == 0.75
    assert abs(qa_d2["last_memory_stats"]["cold_resident_mib"] - qa_d2["last_memory_stats"]["cold_packed_mib"]) < 0.05

    assert RECEIPT_V05_131K_PATH.exists(), f"Missing v0.5 32K-131K receipt: {RECEIPT_V05_131K_PATH}"
    dv131 = json.loads(RECEIPT_V05_131K_PATH.read_text())
    assert dv131["corpus_source"] == "real_file" and dv131["corpus_sha256"] == d16["corpus_sha256"]
    assert set(dv131["by_length"].keys()) == {"32768", "65536", "98304", "131072"}
    for L_str in ("32768", "65536", "98304", "131072"):
        niah = dv131["by_length"][L_str]["tasks"]["niah_single"]
        assert niah["window_only_k0"]["mean_recall"] == 0.0
    for L_str in ("32768", "65536", "98304"):
        d2 = dv131["by_length"][L_str]["tasks"]["niah_single"]["foldkv_prod_v05_dense2_rebased_k16"]
        assert d2["oom"] is False and d2["mean_recall"] == 1.0 and d2["exact_trials"] == 2
        assert abs(d2["last_memory_stats"]["cold_resident_mib"] - d2["last_memory_stats"]["cold_packed_mib"]) < 0.05
    for L_str in ("98304", "131072"):
        assert dv131["by_length"][L_str]["tasks"]["niah_single"]["exact_full_kv"]["oom"] is True
    r131 = dv131["by_length"]["131072"]["tasks"]["niah_single"]["foldkv_prod_v04_rebased_k16"]
    assert r131["oom"] is False and r131["peak_vram_mib"] < 8000.0 and r131["mean_ttft_ms"] < 350.0

    assert RECEIPT_V051_16K_PATH.exists(), f"Missing v0.5.1 16K receipt: {RECEIPT_V051_16K_PATH}"
    dv51_16 = json.loads(RECEIPT_V051_16K_PATH.read_text())
    assert dv51_16["corpus_source"] == "real_file" and dv51_16["corpus_sha256"] == d16["corpus_sha256"]
    assert dv51_16["band_discovery"]["selected_dense_layers_anchor0_top_q2"] == [0, 11]
    e51 = dv51_16["by_length"]["16384"]
    assert e51["tasks"]["niah_multikey"]["foldkv_prod_v05_dense2_rebased_adapt48"]["mean_recall"] == 1.0
    assert e51["macro_summary"]["foldkv_prod_v05_dense2_rebased_adapt48"]["macro_all_tasks"] == 0.625
    assert e51["macro_summary"]["foldkv_prod_v05_dense2_rebased_adapt48"]["macro_retrieval_qa"] == 0.75
    mk_ms = e51["tasks"]["niah_multikey"]["foldkv_prod_v05_dense2_rebased_adapt48"]["last_memory_stats"]
    assert abs(mk_ms["cold_resident_mib"] - mk_ms["cold_packed_mib"]) < 0.05
    assert mk_ms["last_adaptive_k_mean"] > 16.0

    assert RECEIPT_V051_131K_PATH.exists(), f"Missing v0.5.1 131K receipt: {RECEIPT_V051_131K_PATH}"
    dv51_131 = json.loads(RECEIPT_V051_131K_PATH.read_text())
    assert dv51_131["corpus_source"] == "real_file" and dv51_131["corpus_sha256"] == d16["corpus_sha256"]
    a131 = dv51_131["by_length"]["131072"]["tasks"]["niah_single"]["foldkv_prod_v05_dense2_rebased_adapt48"]
    assert a131["oom"] is False and a131["peak_vram_mib"] < 9500.0
    assert abs(a131["last_memory_stats"]["cold_resident_mib"] - a131["last_memory_stats"]["cold_packed_mib"]) < 0.05
    assert a131["last_memory_stats"]["last_radar_pr_mean"] > 25.0


def test_qk_norm_supports_per_head_and_full_width_olmo2() -> None:
    """Verify QK-Norm handles both per-head [d_h] (Qwen3/Gemma4) and full-width [n_h*d_h] (OLMo-2)."""
    torch.manual_seed(0)
    B, n_h, L, d_h = 2, 4, 7, 16
    x = torch.randn(B, n_h, L, d_h)

    per_head_norm = nn.LayerNorm(d_h)
    full_width_norm = nn.LayerNorm(n_h * d_h)
    ref_per_head = per_head_norm(x)
    ref_full_width = full_width_norm(x.transpose(1, 2).reshape(B, L, n_h * d_h)).reshape(B, L, n_h, d_h).transpose(1, 2)

    for fn in (hooks_apply_norm_tensor, monoid_apply_norm_tensor):
        assert torch.allclose(fn(per_head_norm, x), ref_per_head, atol=1e-6)
        assert torch.allclose(fn(full_width_norm, x), ref_full_width, atol=1e-6)


def test_ruler_cwe_scales_to_16k_exact_length() -> None:
    """P1.5 regression: CWE generator must reach exact requested hist_len at 16K+ with 10 realized targets."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from gates.bench_ruler_honest import _fallback_filler_text, build_ruler_tasks

    class _DummyTok:
        bos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [2 + (abs(hash(w)) % 5000) for w in text.split()]

    tasks = build_ruler_tasks(
        _DummyTok(),
        _fallback_filler_text(),
        hist_len=16384,
        window_size=256,
        sink_tokens=4,
        n_per_task=1,
        seed=2026,
    )
    for tname, items in tasks.items():
        assert len(items[0]["hist_ids"]) == 16384, f"Task {tname} returned {len(items[0]['hist_ids'])} != 16384"
    assert len(tasks["cwe_aggregation"][0]["targets"]) == 10
