"""
Dual-Mode Verification & Translation-Validation Suite (`TV-14..TV-17`) for Protocol 5
`FoldCoreArchive` `v0.2.2` (Contract §5.2 Gate 3 Hardening + Stage S5 `d436` Docking).

Run under BOTH:
  - `python -B tests/test_foldcore_archive_v020_gate3.py`
  - `python -B -O tests/test_foldcore_archive_v020_gate3.py`
  - `pytest tests`
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coherence_llm.foldcore_archive import (  # noqa: E402
    FoldCoreArchive,
    FoldCoreArchiveConfig,
    FoldCoreArchiveProtocol,
    LivingMindArchiveAdapter,
    VAULT_FORMAT_VERSION,
    VAULT_MAGIC,
    VAULT_VERSION,
    compute_anchor_rank_and_cond,
    decode_portable_vault_bytes,
    fit_orthogonal_procrustes,
    polar_hemisphere_lift,
    verified_hybrid_vault_pool,
)

_FOUNDATION_ROOT = Path(
    os.environ.get(
        "FOUNDATION_DIR",
        str(REPO_ROOT.parent / "foundation"),
    )
)
D436_DIR = (
    _FOUNDATION_ROOT
    / "experiments"
    / "lm_core"
    / "organism"
    / "studies"
    / "d436_stage_s5_true_5organ_closed_loop_living_mind"
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _unit_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def _make_haar_o_d(rng: np.random.Generator, D: int, *, reflection: bool = False) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((D, D)))
    sgn = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    Q = Q * sgn[None, :]
    det = float(np.linalg.det(Q))
    if reflection and det > 0.0:
        Q[:, 0] *= -1.0
    elif (not reflection) and det < 0.0:
        Q[:, 0] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


def test_v020_gate5_ast_purity_and_zero_argmax() -> None:
    pkg_dir = REPO_ROOT / "coherence_llm" / "foldcore_archive"
    banned_imports = {
        "torch", "jax", "tensorflow", "keras", "mlx", "transformers",
        "sklearn", "scipy", "autograd", "optax", "flax", "pickle", "dill", "ripser",
    }
    banned_calls = {
        "__debug__", "argmax", "argmin", "argsort", "argpartition", "partition",
        "sorted", "sort", "std", "var",
    }
    py_files = sorted(pkg_dir.glob("*.py"))
    _check(len(py_files) >= 5, f"Expected at least 5 archive files, got {len(py_files)}")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                raise AssertionError(f"Bare assert in {fp.name}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    _check(top not in banned_imports, f"Banned import {top} in {fp.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                _check(top not in banned_imports, f"Banned from-import {top} in {fp.name}")
            elif isinstance(node, ast.Name):
                _check(node.id not in banned_calls, f"Banned symbol {node.id} in {fp.name}:{node.lineno}")
            elif isinstance(node, ast.Attribute):
                _check(node.attr not in banned_calls, f"Banned attr {node.attr} in {fp.name}:{node.lineno}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    _check(fn.id not in banned_calls, f"Banned call {fn.id} in {fp.name}:{node.lineno}")
                    if fn.id in ("max", "min"):
                        for kw in node.keywords:
                            _check(kw.arg != "key", f"Banned key= in {fn.id} at {fp.name}:{node.lineno}")
                elif isinstance(fn, ast.Attribute):
                    _check(fn.attr not in banned_calls, f"Banned attr call {fn.attr} in {fp.name}:{node.lineno}")
    _check(isinstance(FoldCoreArchive(FoldCoreArchiveConfig(dim=64)), FoldCoreArchiveProtocol), "Protocol 5 mismatch")


def test_tv14_schur_r1_centered_only_equivariance_and_scale_invariance() -> None:
    rng = np.random.default_rng(14001)
    D, P, B = 64, 32, 16
    cone = rng.standard_normal(D)
    cone /= np.linalg.norm(cone)

    pages_K = [_unit_rows(0.75 * cone[None, :] + 0.45 * rng.standard_normal((B, D))) for _ in range(P)]
    pages_V = [_unit_rows(rng.standard_normal((B, D))) for _ in range(P)]

    arc_a = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="centered_only", seed=14))
    for i in range(P):
        arc_a.fold_episode_page(pages_K[i], pages_V[i])
    _check(arc_a.cold_index_pr > 4.0, f"Expected wide Schur_R1 PR > 4.0, got {arc_a.cold_index_pr}")

    # 1. Exact scale invariance of mapped unit direction across query norms
    q = pages_K[7][3]
    q_m1, _ = arc_a._map_query_with_unnormalized_energy(0.45 * q)
    q_m2, _ = arc_a._map_query_with_unnormalized_energy(1.00 * q)
    q_m3, _ = arc_a._map_query_with_unnormalized_energy(2.75 * q)
    _check(float(np.max(np.abs(q_m1 - q_m2))) < 1e-14, "Scale invariance violated (0.45 vs 1.0)")
    _check(float(np.max(np.abs(q_m2 - q_m3))) < 1e-14, "Scale invariance violated (1.0 vs 2.75)")

    # 2. Exact O(64) equivariance under improper reflection (det = -1)
    Q_ref = _make_haar_o_d(rng, D, reflection=True)
    arc_b = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="centered_only", seed=14))
    for i in range(P):
        arc_b.fold_episode_page(pages_K[i] @ Q_ref.T, pages_V[i] @ Q_ref.T)
    ha, ea, _ = arc_a._compute_radar_drives(q)
    hb, eb, _ = arc_b._compute_radar_drives(Q_ref @ q)
    _check(float(np.max(np.abs(ha - hb))) < 1e-13, f"Schur_R1 drive O(D) diff {np.max(np.abs(ha - hb)):.3e}")
    _check(float(np.max(np.abs(ea - eb))) < 1e-13, f"Schur_R1 energy O(D) diff {np.max(np.abs(ea - eb)):.3e}")
    _check(abs(arc_a.cold_index_pr - arc_b.cold_index_pr) < 1e-12, "Schur_R1 PR not O(D)-invariant")

    # 3. Exact zero-vector guard in polar_hemisphere_lift (closes R3 P2-22)
    z1 = polar_hemisphere_lift(np.zeros(D, dtype=np.float64))
    _check(z1.shape == (D + 1,) and float(np.max(np.abs(z1))) == 0.0, "1D zero lift must be exact 0")
    z2 = polar_hemisphere_lift(np.vstack([np.zeros(D), q]))
    _check(float(np.max(np.abs(z2[0]))) == 0.0, "2D zero row lift must be exact 0")
    _check(abs(float(np.linalg.norm(z2[1])) - 1.0) < 1e-14, "2D unit row lift must have unit norm")


def test_tv15_causalsm_v2_zero_drift_mdl_equivariance_and_scale_p256() -> None:
    rng = np.random.default_rng(15001)
    D, P, B = 64, 256, 8
    cone = rng.standard_normal(D)
    cone /= np.linalg.norm(cone)

    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="causal_sherman_morrison", sm_eps0=1.0, seed=15))
    frozen_first: list[np.ndarray] = []
    pages_K = []
    for p_i in range(P):
        Kp = _unit_rows(0.80 * cone[None, :] + 0.45 * rng.standard_normal((B, D)))
        pages_K.append(Kp)
        d = arc.fold_episode_page(Kp, Kp)
        if p_i < 8:
            frozen_first.append(d.centroid_cold.copy())
        for j in range(len(frozen_first)):
            drift = float(np.max(np.abs(arc.get_page_descriptor(j).centroid_cold - frozen_first[j])))
            _check(drift == 0.0, f"CausalSM v2 centroid drift {drift} on page {j} after folding {p_i}")

    mdl_err = arc.sherman_morrison_mdl_error()
    _check(mdl_err < 1e-11, f"CausalSM v2 MDL error too large: {mdl_err:.3e}")
    _check(arc.cold_index_pr > 10.0, f"Expected wide CausalSM v2 PR > 10, got {arc.cold_index_pr}")

    # Exact O(64) equivariance of CausalSM v2 Mahalanobis drives & PR under det=-1 reflection!
    Q_ref = _make_haar_o_d(rng, D, reflection=True)
    arc_ref = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="causal_sherman_morrison", sm_eps0=1.0, seed=15))
    for p_i in range(P):
        arc_ref.fold_episode_page(pages_K[p_i] @ Q_ref.T, pages_K[p_i] @ Q_ref.T)
    q = pages_K[42][2]
    ha, ea, _ = arc._compute_radar_drives(q)
    hb, eb, _ = arc_ref._compute_radar_drives(Q_ref @ q)
    _check(float(np.max(np.abs(ha - hb))) < 1e-12, f"CausalSM v2 drive O(D) diff {np.max(np.abs(ha - hb)):.3e}")
    _check(float(np.max(np.abs(ea - eb))) < 1e-12, f"CausalSM v2 energy O(D) diff {np.max(np.abs(ea - eb)):.3e}")
    _check(abs(arc.cold_index_pr - arc_ref.cold_index_pr) < 1e-10, "CausalSM v2 PR not O(D)-invariant")


def test_tv16_fail_closed_vault_import_codec_refold_and_verified_pool() -> None:
    rng = np.random.default_rng(16001)
    D = 64
    arc_a = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="centered_only", seed=16))
    for _ in range(6):
        K = _unit_rows(rng.standard_normal((8, D)))
        arc_a.fold_episode_page(K, K)

    # 1. Fail-closed refold_pages underflow check (closes R3 P2-18)
    raised = False
    try:
        arc_a.refold_pages([0])
    except ValueError:
        raised = True
    _check(raised, "refold_pages MUST fail closed when page was never unfolded")

    arc_a.unfold_pages_exact([0])
    # Active unfolded page blocks import_portable_vault unless allow_replace_active=True (closes R3 P2-19)
    anc_full = _unit_rows(rng.standard_normal((96, D)))
    _, v_bytes_full = arc_a.export_portable_vault(anc_full)
    Q = _make_haar_o_d(rng, D, reflection=True)
    anc_tgt = anc_full @ Q.T
    raised = False
    try:
        arc_a.import_portable_vault(v_bytes_full, anc_tgt)
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST fail closed when pages are actively unfolded")

    arc_a.refold_pages([0])
    # Second refold must fail closed
    raised = False
    try:
        arc_a.refold_pages([0])
    except ValueError:
        raised = True
    _check(raised, "Double refold_pages MUST fail closed")

    # 2. Underdetermined M_anc = 32 < D = 64 MUST fail closed by default (closes Opus P1-2)
    anc_m32 = anc_full[:32]
    _, v_bytes_m32 = arc_a.export_portable_vault(anc_m32)
    arc_b = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="centered_only", seed=17))
    arc_b.fold_episode_page(_unit_rows(rng.standard_normal((8, D))), _unit_rows(rng.standard_normal((8, D))))
    raised = False
    try:
        arc_b.import_portable_vault(v_bytes_m32, anc_m32 @ Q.T)
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST fail closed for M_anc < D")
    _check(arc_b.n_retained_pages == 1, "Failed import mutated existing archive!")

    # 3. Numerically rank-deficient M_anc = 96 spanning only a 32-D subspace MUST fail closed
    U_sub, _ = np.linalg.qr(rng.standard_normal((D, 32)))
    anc_lowrank = _unit_rows(rng.standard_normal((96, 32)) @ U_sub.T)
    rk, cr = compute_anchor_rank_and_cond(anc_lowrank)
    _check(rk == 32 and cr < 1e-10, f"Expected rank 32, got rank={rk}, cond={cr}")
    _, v_bytes_lr = arc_a.export_portable_vault(anc_lowrank)
    raised = False
    try:
        arc_b.import_portable_vault(v_bytes_lr, anc_lowrank @ Q.T)
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST fail closed for rank-deficient M>=D anchors")

    # 4. Permuted anchors & noisy 40-deg anchors MUST fail closed on alignment gate (closes R3 P2-15)
    perm = rng.permutation(96)
    raised = False
    try:
        arc_b.import_portable_vault(v_bytes_full, anc_tgt[perm])
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST fail closed on permuted anchors")

    ang40 = math.radians(40.0)
    n40 = _unit_rows(rng.standard_normal((96, D)))
    n40 = _unit_rows(n40 - np.sum(n40 * anc_tgt, axis=1, keepdims=True) * anc_tgt)
    anc_40 = math.cos(ang40) * anc_tgt + math.sin(ang40) * n40
    raised = False
    try:
        arc_b.import_portable_vault(v_bytes_full, anc_40)
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST fail closed on 40-deg misaligned anchors")

    # Clean deg00 import succeeds and records full rank + healthy cond ratio!
    hdr = arc_b.import_portable_vault(v_bytes_full, anc_tgt)
    _check(hdr.n_pages == 6 and arc_b.last_import_anchor_rank == D and arc_b.last_import_anchor_cond_ratio > 0.1,
           f"Clean import telemetry bad: rank={arc_b.last_import_anchor_rank}, cond={arc_b.last_import_anchor_cond_ratio}")

    # 5. Codec hardening: non-dict archive_meta, JSON Infinity, string has_sketch, & None time_cell_dim -> ValueError!
    for bad_hdr in [
        '{"format_version":"platonic-vault-v1","ambient_dim":4,"n_anchors":1,"n_pages":0,"anchor_gram_sha256":"x","pages":[],"archive_meta":["not_a_dict"]}',
        '{"format_version":"platonic-vault-v1","ambient_dim":Infinity,"n_anchors":1,"n_pages":0,"anchor_gram_sha256":"x","pages":[]}',
        '{"format_version":"platonic-vault-v1","ambient_dim":4,"n_anchors":1,"n_pages":1,"anchor_gram_sha256":"x","pages":[{"page_id":0,"n_tokens":1,"content_frame_pos":0,"folded_state_sha256":"y","has_sketch":"false"}]}',
    ]:
        hb = bad_hdr.encode("utf-8")
        pay = struct.pack("<8sII", VAULT_MAGIC, VAULT_VERSION, len(hb)) + hb
        raw = pay + hashlib.sha256(pay).digest()
        raised = False
        try:
            decode_portable_vault_bytes(raw)
        except ValueError:
            raised = True
        _check(raised, f"Codec MUST raise ValueError on malformed header: {bad_hdr[:50]}")

    # Also test `time_cell_dim: None` inside archive_meta raises ValueError (not TypeError) on import!
    a4 = np.eye(4, dtype=np.float64)
    g4_sha = hashlib.sha256(np.ascontiguousarray(a4 @ a4.T, dtype="<f8").tobytes()).hexdigest()
    hdr_tcd = json.dumps(
        {
            "format_version": VAULT_FORMAT_VERSION,
            "ambient_dim": 4,
            "n_anchors": 4,
            "n_pages": 0,
            "anchor_gram_sha256": g4_sha,
            "archive_meta": {"time_cell_dim": None},
            "pages": [],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    pay_tcd = struct.pack("<8sII", VAULT_MAGIC, VAULT_VERSION, len(hdr_tcd)) + hdr_tcd + np.ascontiguousarray(a4, dtype="<f8").tobytes()
    raw_tcd = pay_tcd + hashlib.sha256(pay_tcd).digest()
    arc_4 = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, radar_mode="centered_only", seed=19))
    raised = False
    try:
        arc_4.import_portable_vault(raw_tcd, a4)
    except ValueError:
        raised = True
    _check(raised, "import_portable_vault MUST normalize time_cell_dim=None to ValueError")

    # 6. verified_hybrid_vault_pool fail-closed without probes, tau_abs_floor=0.0 probe gating,
    #    sigma bounds [0,1], & clean-anchor Byzantine rescue!
    v_true = np.zeros(D, dtype=np.float64)
    v_true[0] = 1.0
    v_byz = np.zeros(D, dtype=np.float64)
    v_byz[1] = 1.0
    cands = [v_true, v_true, v_true, v_byz, v_byz]
    taus = [0.90, 0.85, 0.85, 0.92, 0.92]  # Clean-anchor Byzantine has HIGH tau_m!
    raised = False
    try:
        verified_hybrid_vault_pool(cands, taus)
    except ValueError:
        raised = True
    _check(raised, "verified_hybrid_vault_pool MUST fail closed when grounded_probe_scores=None")

    for bad_sig in ([1.2, 0.5, 0.5, 0.5, 0.5], [-0.1, 0.5, 0.5, 0.5, 0.5]):
        raised = False
        try:
            verified_hybrid_vault_pool(cands, taus, grounded_probe_scores=bad_sig)
        except ValueError:
            raised = True
        _check(raised, f"verified_hybrid_vault_pool MUST reject out-of-range sigma {bad_sig}")

    # v0.2.2 P2-9 regression tests: probe_abs_floor <= 0 / > 1 and out-of-range taus MUST raise ValueError!
    for bad_floor in (0.0, -0.1, 1.5, float("nan")):
        raised = False
        try:
            verified_hybrid_vault_pool(cands, taus, grounded_probe_scores=[0.8] * 5, probe_abs_floor=bad_floor)
        except ValueError:
            raised = True
        _check(raised, f"verified_hybrid_vault_pool MUST reject invalid probe_abs_floor={bad_floor}")

    for bad_taus in ([1.2, 0.5, 0.5, 0.5, 0.5], [-0.1, 0.5, 0.5, 0.5, 0.5]):
        raised = False
        try:
            verified_hybrid_vault_pool(cands, bad_taus, grounded_probe_scores=[0.8] * 5)
        except ValueError:
            raised = True
        _check(raised, f"verified_hybrid_vault_pool MUST reject out-of-range taus {bad_taus}")
        raised = False
        try:
            verified_hybrid_vault_pool(cands, bad_taus, allow_untrusted_pooling=True)
        except ValueError:
            raised = True
        _check(raised, f"verified_hybrid_vault_pool MUST reject out-of-range taus even with allow_untrusted_pooling=True")

    # Gemini P1-1 regression test: tau_abs_floor=0.0, tau_rel_floor=0.0 MUST still zero probe-failed vaults!
    _, w_zero_floor, _ = verified_hybrid_vault_pool(
        [v_true, v_byz], [0.9, 0.9], grounded_probe_scores=[0.8, 0.0],
        tau_abs_floor=0.0, tau_rel_floor=0.0, probe_abs_floor=0.20, power=0.0,
    )
    _check(abs(float(w_zero_floor[0]) - 1.0) < 1e-12 and float(w_zero_floor[1]) == 0.0,
           f"tau_abs_floor=0.0 failed open on partial probe fail: {w_zero_floor}")
    p_all_fail, w_all_fail, rn_all_fail = verified_hybrid_vault_pool(
        [v_true, v_byz], [0.9, 0.9], grounded_probe_scores=[0.0, 0.0],
        tau_abs_floor=0.0, tau_rel_floor=0.0, probe_abs_floor=0.20, power=0.25,
    )
    _check(float(np.max(np.abs(w_all_fail))) == 0.0 and rn_all_fail == 0.0 and float(np.max(np.abs(p_all_fail))) == 0.0,
           f"tau_abs_floor=0.0 failed open on all-probe fail: {w_all_fail}")

    probes = [0.90, 0.85, 0.82, 0.05, 0.05]  # Grounded probes catch clean-anchor poisoning!
    pooled, weights, _ = verified_hybrid_vault_pool(cands, taus, grounded_probe_scores=probes)
    _check(float(weights[3]) == 0.0 and float(weights[4]) == 0.0, f"Clean-anchor Byzantine not zeroed: {weights}")
    _check(float(np.dot(pooled, v_true)) > 0.999999, "Grounded probe pool failed to recover true direction")


def test_tv17_stage_s5_d436_live_body_and_wire_om_docking() -> None:
    if not D436_DIR.exists():
        msg = (
            f"Sibling Foundation repo not found at {D436_DIR}; "
            "set FOUNDATION_DIR to run live Stage S5 docking."
        )
        if os.environ.get("REQUIRE_FOUNDATION") == "1":
            raise RuntimeError(msg)
        if "pytest" in sys.modules:
            import pytest  # type: ignore

            pytest.skip(msg)
        print(f"[SKIP] test_tv17_stage_s5_d436_live_body_and_wire_om_docking ({msg})")
        return
    if str(D436_DIR) not in sys.path:
        sys.path.insert(0, str(D436_DIR))
    import d436_body as b5  # type: ignore

    rng = np.random.default_rng(17001)
    D = 64
    # Build Stage S5 active MetriplecticGaugeWireS5 with live skew-symmetric so(64) generators
    A1 = rng.standard_normal((D, D)) * 0.1
    om1 = 0.5 * (A1 - A1.T)
    A2 = rng.standard_normal((D, D)) * 0.1
    om2 = 0.5 * (A2 - A2.T)
    wire = b5.MetriplecticGaugeWireS5(
        dim=D,
        live_om_a={101: om1.copy(), 102: om2.copy()},
        live_om_order=(101, 102),
        discovered_operator_ids=[101, 102],
        snap_fillers_to_identity=True,
    )
    cfg = b5.S5BodyConfig(dim=D, n_fast_registers=192, n_outer_registers=32)
    body = b5.LivingMindS5Body(cfg, seed=17001, wire=wire)
    # Commit 4 I_outer facts
    for _ in range(4):
        xk = rng.standard_normal(D)
        xk /= np.linalg.norm(xk)
        yv = rng.standard_normal(D)
        yv /= np.linalg.norm(yv)
        body.present_and_learn(xk, yv, commit_broadcast=1.0, rng_use=rng)

    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="causal_sherman_morrison", sm_eps0=1.0, seed=17))
    adapter = LivingMindArchiveAdapter(body, arc, paging_slots=64, page_size=16)

    # Ingest 4 full pages (64 facts) through live Stage S5 body -> Cold tier
    stored_pairs = []
    for _ in range(64):
        k = rng.standard_normal(D)
        k /= np.linalg.norm(k)
        v = rng.standard_normal(D)
        v /= np.linalg.norm(v)
        stored_pairs.append((k, v))
        adapter.ingest_fact(k, v, learn_in_hot_body=True, rng_use=rng)

    _check(arc.n_retained_pages == 4, f"Expected at least 4 folded pages, got {arc.n_retained_pages}")
    hits = 0
    for idx in range(0, 64, 4):
        qk, qv = stored_pairs[idx]
        res = adapter.query_two_tier_recall(qk, top_k_pages=2, check_hot_first=False, rng_use=rng)
        if int(res["n_lit"]) == 1 and float(np.dot(res["y_out"], qv)) > 0.90:
            hits += 1

    _check(hits >= 15, f"Expected >= 15/16 Stage S5 cold recalls, got {hits}/16")
    _check(adapter.outer_arrays_compared_count > 0, "I_outer drift monitor never compared any arrays!")
    _check(adapter.wire_live_om_arrays_compared_count > 0, "wire.live_om_a drift monitor never compared any arrays!")
    _check(adapter.max_outer_drift_during_paging == 0.0, f"Stage S5 I_outer drift: {adapter.max_outer_drift_during_paging}")
    _check(adapter.max_wire_live_om_drift_during_paging == 0.0,
           f"Stage S5 wire.live_om_a drift: {adapter.max_wire_live_om_drift_during_paging}")
    _check(float(np.max(np.abs(body.wire.live_om_a[101] - om1))) == 0.0, "live_om_a[101] mutated!")
    _check(float(np.max(np.abs(body.wire.live_om_a[102] - om2))) == 0.0, "live_om_a[102] mutated!")

    # Negative fail-closed drift monitor checks (Opus P1-3, Gemini P1-2, & v0.2.2 P2-7/P2-8/P2-10):
    # Deleted key, added key, shape mutation, non-Mapping, empty-mapping growth, nested key order,
    # NaN in live_om_a or I_outer MUST trip drift == inf; snapshot exception MUST NOT leak refcount!
    snap_w = adapter._snapshot_wire_live_om()
    snap_o = adapter._snapshot_outer()
    saved_101 = body.wire.live_om_a.pop(101)
    adapter._check_wire_live_om_drift(snap_w)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "Deleted live_om_a key failed open!")
    body.wire.live_om_a[101] = saved_101

    # Added key in live_om_a (P2-7)
    adapter.max_wire_live_om_drift_during_paging = 0.0
    body.wire.live_om_a[999] = np.zeros((D, D), dtype=np.float64)
    adapter._check_wire_live_om_drift(snap_w)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "Added live_om_a key failed open!")
    body.wire.live_om_a.pop(999)

    # Shape change in live_om_a (P2-7)
    adapter.max_wire_live_om_drift_during_paging = 0.0
    body.wire.live_om_a[101] = np.zeros((D - 1, D - 1), dtype=np.float64)
    adapter._check_wire_live_om_drift(snap_w)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "Shape change in live_om_a failed open!")
    body.wire.live_om_a[101] = saved_101

    # live_om_a replaced by non-Mapping (P2-7)
    adapter.max_wire_live_om_drift_during_paging = 0.0
    orig_live_om = body.wire.live_om_a
    body.wire.live_om_a = "not_a_mapping"
    adapter._check_wire_live_om_drift(snap_w)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "Non-Mapping live_om_a failed open!")
    body.wire.live_om_a = orig_live_om

    # Empty mapping -> added key later (P2-8)
    adapter.max_wire_live_om_drift_during_paging = 0.0
    body.wire.live_om_a = {}
    snap_empty = adapter._snapshot_wire_live_om()
    _check(snap_empty == {}, "Empty live_om_a snapshot should be {} (not None)!")
    body.wire.live_om_a[777] = np.eye(D, dtype=np.float64)
    adapter._check_wire_live_om_drift(snap_empty)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "Added key to empty live_om_a failed open!")

    # Nested mapping compared by key, not position (P2-8)
    adapter.max_wire_live_om_drift_during_paging = 0.0
    m_a = np.eye(4, dtype=np.float64)
    m_b = 2.0 * np.eye(4, dtype=np.float64)
    body.wire.live_om_a = {1: {"a": m_a.copy(), "b": m_b.copy()}}
    snap_nested = adapter._snapshot_wire_live_om()
    body.wire.live_om_a = {1: {"b": m_b.copy(), "a": m_a.copy()}}  # reversed insertion order, identical keys/values
    adapter._check_wire_live_om_drift(snap_nested)
    _check(adapter.max_wire_live_om_drift_during_paging == 0.0, "Nested mapping key-order permutation caused false drift!")
    body.wire.live_om_a = {1: {"a": m_b.copy(), "b": m_a.copy()}}  # swapped values under keys
    adapter._check_wire_live_om_drift(snap_nested)
    _check(adapter.max_wire_live_om_drift_during_paging >= 1.0 - 1e-12, "Nested mapping swapped values missed!")
    body.wire.live_om_a = orig_live_om

    adapter.max_wire_live_om_drift_during_paging = 0.0
    body.wire.live_om_a[102][0, 0] = float("nan")
    adapter._check_wire_live_om_drift(snap_w)
    _check(math.isinf(adapter.max_wire_live_om_drift_during_paging), "NaN in live_om_a failed open!")
    body.wire.live_om_a[102][0, 0] = om2[0, 0]

    # I_outer NaN & shape change (P2-7)
    adapter.max_outer_drift_during_paging = 0.0
    orig_K = body.K
    body.K = np.zeros((body.M_fast + 1, D), dtype=np.float64)  # wrong outer row count!
    adapter._check_outer_drift(snap_o)
    _check(math.isinf(adapter.max_outer_drift_during_paging), "I_outer shape change failed open!")
    body.K = orig_K

    adapter.max_outer_drift_during_paging = 0.0
    body.K[body.M_fast, 0] = float("nan")
    adapter._check_outer_drift(snap_o)
    _check(math.isinf(adapter.max_outer_drift_during_paging), "NaN in I_outer failed open!")
    body.K[body.M_fast, 0] = snap_o[0][0, 0]

    # v0.2.2 P2-10: exception during snapshot after unfold MUST NOT leak refcount!
    orig_snap_fn = adapter._snapshot_outer
    def _boom_snap():
        raise RuntimeError("injected snapshot fault")
    adapter._snapshot_outer = _boom_snap  # type: ignore[method-assign]
    raised = False
    try:
        adapter.query_two_tier_recall(stored_pairs[0][0], top_k_pages=2, check_hot_first=False, rng_use=rng)
    except RuntimeError:
        raised = True
    finally:
        adapter._snapshot_outer = orig_snap_fn  # type: ignore[method-assign]
    _check(raised, "Expected injected snapshot fault to propagate")
    _check(all(arc._pages[pid].unfolded_refcount == 0 for pid in arc._page_id_order),
           "Refcount leaked after exception between unfold_pages_exact and eviction barrier!")

    # v0.2.2 transparent CausalSM byte accounting check
    b_acct = arc.memory_byte_accounting()
    _check(b_acct["hot_sm_cache_bytes"] == (4 * D + 4) * 8, f"Unexpected hot_sm_cache_bytes: {b_acct}")
    _check(b_acct["hot_resident_total_bytes"] == b_acct["hot_radar_index_bytes"] + b_acct["hot_sm_cache_bytes"],
           f"Unexpected hot_resident_total_bytes: {b_acct}")


def main() -> None:
    tests = [
        test_v020_gate5_ast_purity_and_zero_argmax,
        test_tv14_schur_r1_centered_only_equivariance_and_scale_invariance,
        test_tv15_causalsm_v2_zero_drift_mdl_equivariance_and_scale_p256,
        test_tv16_fail_closed_vault_import_codec_refold_and_verified_pool,
        test_tv17_stage_s5_d436_live_body_and_wire_om_docking,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PROTOCOL 5 v0.2.0 / GATE 3 / TV-14..17 TESTS PASSED!")


if __name__ == "__main__":
    main()
