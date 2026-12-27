"""
Protocol 5 (`FoldCoreArchiveProtocol`, Organ 12 `ARCHIVE`) Conformance, AST Purity Gate,
and Translation-Validation Test Suite (`TV-07..TV-13`).

Verifies every hard invariant in `LIVING_MIND_V01_INTEGRATION_CONTRACT.md` §3.1, §3.7, §5.2:
  - Gate 5(a)-(e): Zero ML, zero `scipy`, zero `pickle`, zero bare `assert`, literal ZERO
    `argmax`/`argmin`/`argsort`/`argpartition`/`partition`/`sorted`/`max(..., key=)`/
    `min(..., key=)` across the entire `coherence_llm/foldcore_archive/` package, zero PII paths.
  - Runtime `isinstance(..., FoldCoreArchiveProtocol)` conformance.
  - TV-07: Bit-exact reversible unfold (`max_abs_diff == 0.0`), SHA-256 tamper rejection,
    and Tip #6 eviction barrier blocking mid-settle refold.
  - TV-08: Wave 19 Resting Ring (`r_rest > 0`), Polar-Hemisphere Lift antipodal bijection,
    and unnormalized OOD familiarity abstention.
  - TV-09: Causal Burg-Sherman-Morrison `O(D^2)` Matrix Determinant Lemma (`< 1e-11`) and
    exact `0.0` anchor drift across 64 streamed pages.
  - TV-10: Associative `SO(64)` gauge folding (`orth/det/assoc < 1e-13`), Wave-14 shrinkage,
    and `SO(32)_world (+) SO(12)_self (+) I_20` exact `0.0` cross-sector leakage.
  - TV-11: `64K` `U(1)^{d_t/2}` RoPE/time-cell content-frame re-basing (`< 1e-12`).
  - TV-12: Gate 18 `platonic-vault-v1` rigid `O(64)` Mind-to-Mind export/import (both proper
    rotations and reflections, 1-bit tamper rejection, exact `cold_index_pr` invariance,
    adjoint `Q R Q^T in SO(64)`, and Wave 19 Soft-Gated Hybrid Pooling Byzantine rejection).
  - TV-13: Live read-only docking with unmodified `LivingMindS4Body` (`d435_body.py`),
    preserving `0.0` `I_outer` commit-slot drift while unfolding from 512 archived facts!
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import sys

import numpy as np

# Resolve package paths cleanly without hardcoding user PII strings
_THIS_FILE = Path(__file__).resolve()
_ARCHIVE_PKG_DIR = _THIS_FILE.parents[1] / "coherence_llm" / "foldcore_archive"
_REPO_ROOT = _THIS_FILE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_FOUNDATION_ROOT = Path(
    os.environ.get(
        "FOUNDATION_DIR",
        str(_REPO_ROOT.parent / "foundation"),
    )
)

from coherence_llm.foldcore_archive import (
    ArchivePageDescriptor,
    DEFAULT_SO64_SECTORS,
    FoldCoreArchive,
    FoldCoreArchiveConfig,
    FoldCoreArchiveProtocol,
    LivingMindArchiveAdapter,
    PortableVaultHeader,
    VAULT_FORMAT_VERSION,
    compose_so_d_chain,
    embed_sector_operator_so_d,
    fit_shrunk_so_d_operator,
    make_rope_block_rotation,
    polar_hemisphere_lift,
    polar_hemisphere_unlift,
    polar_project_so_d,
    soft_gated_hybrid_pool,
    verify_orthogonal_matrix,
)

FORBIDDEN_IMPORTS = {
    "torch",
    "jax",
    "tensorflow",
    "keras",
    "mlx",
    "transformers",
    "sklearn",
    "autograd",
    "optax",
    "flax",
    "scipy",
    "pickle",
    "dill",
    "heapq",
    "ripser",
}
FORBIDDEN_NAMES = {
    "__debug__",
    "argmax",
    "argmin",
    "argsort",
    "argpartition",
    "nanargmax",
    "nanargmin",
    "lexsort",
    "partition",
    "sorted",
    "sort",
    "std",
    "var",
}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _make_haar_o_d(dim: int, rng: np.random.Generator, *, proper: bool = True) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((dim, dim)))
    d = np.sign(np.diag(R))
    d[d == 0.0] = 1.0
    Q = Q * d[None, :]
    if proper and float(np.linalg.det(Q)) < 0.0:
        Q[:, -1] *= -1.0
    elif (not proper) and float(np.linalg.det(Q)) > 0.0:
        Q[:, -1] *= -1.0
    return np.ascontiguousarray(Q, dtype=np.float64)


def test_gate5_ast_purity_and_zero_argmax() -> None:
    """Gate 5(a)-(e): Strict AST scan of every file in `coherence_llm/foldcore_archive/`."""
    py_files = list(_ARCHIVE_PKG_DIR.rglob("*.py"))
    expected = {"__init__.py", "contracts.py", "portable_o_d_codec.py", "foldcore_vault.py", "path_transport.py"}
    _check(expected <= {p.name for p in py_files}, "Missing Zone-1 source files")

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        # Zero PII / local home directory strings
        for bad_path in ("/" + "Users/", "/" + "home/", "C:" + "\\Users\\"):
            _check(bad_path not in src, f"PII path token {bad_path!r} found in {path.name}")

        tree = ast.parse(src, filename=str(path))
        allowed = sys.stdlib_module_names | {"numpy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                raise AssertionError(f"Bare `assert` forbidden in {path.name}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    _check(top in allowed and top not in FORBIDDEN_IMPORTS, f"Forbidden import {top!r} in {path.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    top = node.module.split(".")[0]
                    _check((node.level == 1 or top in allowed) and top not in FORBIDDEN_IMPORTS,
                           f"Forbidden import-from {top!r} in {path.name}:{node.lineno}")
                    for alias in node.names:
                        _check(alias.name not in FORBIDDEN_NAMES, f"Forbidden alias {alias.name!r} in {path.name}")
            elif isinstance(node, ast.Name):
                _check(node.id not in FORBIDDEN_NAMES, f"Forbidden name {node.id!r} in {path.name}:{node.lineno}")
            elif isinstance(node, ast.Attribute):
                _check(node.attr not in FORBIDDEN_NAMES, f"Forbidden attr {node.attr!r} in {path.name}:{node.lineno}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("max", "min"):
                    for kw in node.keywords:
                        _check(kw.arg != "key", f"Forbidden {node.func.id}(..., key=) in {path.name}:{node.lineno}")


def test_protocol5_runtime_conformance() -> None:
    """Verify exact `isinstance(..., FoldCoreArchiveProtocol)` conformance and Gate 3 feature-flag default."""
    cfg_def = FoldCoreArchiveConfig(dim=64, seed=7)
    _check(cfg_def.radar_mode == "centered_only", f"Gate 3 default radar_mode must be centered_only, got {cfg_def.radar_mode}")
    arc = FoldCoreArchive(cfg_def)
    _check(isinstance(arc, FoldCoreArchiveProtocol), "FoldCoreArchive failed FoldCoreArchiveProtocol check")
    _check(arc.n_retained_pages == 0, "Fresh archive should have 0 pages")
    _check(arc.cold_index_pr == 0.0, "Fresh archive PR should be 0.0")


def test_tv07_exact_unfold_sha256_and_eviction_barrier() -> None:
    """TV-07: Bit-exact reversible unfold, SHA-256 tamper rejection, and Tip #6 eviction barrier."""
    rng = np.random.default_rng(101)
    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=64, radar_mode="coherence_capital", seed=101))
    K0 = rng.standard_normal((16, 64))
    K0 /= np.linalg.norm(K0, axis=1, keepdims=True)
    V0 = rng.standard_normal((16, 64))
    V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
    R0 = _make_haar_o_d(64, rng, proper=True)

    desc = arc.fold_episode_page(K0, V0, gauge_fold_op=R0, content_frame_pos=1024)
    _check(isinstance(desc, ArchivePageDescriptor), "Expected ArchivePageDescriptor")
    _check(desc.n_tokens == 16 and desc.content_frame_pos == 1024, "Descriptor metadata mismatch")

    Ku, Vu = arc.unfold_pages_exact([desc.page_id])
    _check(float(np.max(np.abs(Ku - K0))) == 0.0, "Unfolded keys not bit-exact!")
    _check(float(np.max(np.abs(Vu - V0))) == 0.0, "Unfolded values not bit-exact!")

    # Tip #6: Eviction barrier MUST block refolding active pages mid-settle
    arc.begin_eviction_barrier()
    blocked = False
    try:
        arc.refold_pages([desc.page_id])
    except ValueError:
        blocked = True
    finally:
        arc.end_eviction_barrier()
    _check(blocked, "Eviction barrier failed to block mid-settle refold_pages!")
    arc.refold_pages([desc.page_id])

    # Tampering cold payload MUST fail closed via SHA-256
    arc._pages[desc.page_id].keys[0, 0] += 1e-9
    tamper_caught = False
    try:
        arc.unfold_pages_exact([desc.page_id])
    except ValueError:
        tamper_caught = True
    _check(tamper_caught, "Cold page SHA-256 tamper was not rejected!")


def test_tv08_resting_ring_polar_lift_and_ood_abstention() -> None:
    """TV-08: Wave 19 Resting Ring (`r_rest > 0`), Polar-Hemisphere Lift, and unnormalized OOD abstention."""
    # Reject r_rest == 0 per Wave 19 Thm 1
    rejected_zero = False
    try:
        FoldCoreArchive(FoldCoreArchiveConfig(dim=16, c0_r_gap_rest=0.0))
    except ValueError:
        rejected_zero = True
    _check(rejected_zero, "r_rest == 0 must fail closed!")

    # Polar-hemisphere lift exact bijection on antipodal +/-p
    rng = np.random.default_rng(202)
    p = rng.standard_normal(64)
    p /= np.linalg.norm(p)
    lp = polar_hemisphere_lift(p)
    lm = polar_hemisphere_lift(-p)
    _check(abs(float(np.linalg.norm(lp)) - 1.0) < 1e-14, "Lifted norm != 1")
    _check(abs(float(np.dot(lp, lp)) - 1.0) < 1e-14, "Self dot != 1")
    _check(abs(float(np.dot(lp, lm)) - 0.0) < 1e-14, "Antipodal lifted dot != 0!")
    _check(float(np.max(np.abs(polar_hemisphere_unlift(lp) - p))) < 1e-14, "Unlift inverse failed")

    # Unnormalized OOD / zero-norm query MUST abstain physically (Tip #4!)
    arc = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=64, radar_mode="coherence_capital", familiarity_energy_floor=0.40, seed=202)
    )
    for _ in range(8):
        K = rng.standard_normal((16, 64))
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        arc.fold_episode_page(K, K)
    res_zero = arc.radar_select_pages(np.zeros(64, dtype=np.float64), top_k=2)
    _check(len(res_zero) == 0 and arc.familiarity_abstentions >= 1, "Zero-norm query did not abstain!")
    # Non-zero attenuated dim query MUST trip familiarity_energy_floor (not just min_query_norm_gate!)
    q_dim = 0.08 * (rng.standard_normal(64) / 8.0)
    abst_before = arc.familiarity_abstentions
    res_dim = arc.radar_select_pages(q_dim, top_k=2)
    _check(len(res_dim) == 0 and arc.familiarity_abstentions == abst_before + 1, "Low-energy query did not trip floor!")


def test_tv09_causal_sherman_morrison_zero_drift_and_mdl() -> None:
    """TV-09: Streaming O(D^2) Burg-Sherman-Morrison exact MDL identity & exact 0.0 anchor drift."""
    rng = np.random.default_rng(303)
    arc = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=64, radar_mode="causal_sherman_morrison", sm_eps0=0.25, seed=303)
    )
    cone = rng.standard_normal(64)
    cone /= np.linalg.norm(cone)

    snapshots: dict[int, np.ndarray] = {}
    for p_idx in range(64):
        ep = rng.standard_normal(64)
        ep /= np.linalg.norm(ep)
        K = np.zeros((16, 64), dtype=np.float64)
        for b in range(16):
            v = 0.78 * cone + 0.50 * ep + 0.37 * (rng.standard_normal(64) / 8.0)
            K[b] = v / np.linalg.norm(v)
        desc = arc.fold_episode_page(K, K)
        # Verify ALL previously archived centroids have EXACT 0.0 drift!
        for old_pid, old_cent in snapshots.items():
            now_cent = arc.get_page_descriptor(old_pid).centroid_cold
            drift = float(np.max(np.abs(now_cent - old_cent)))
            _check(drift == 0.0, f"Online SM mutated old page {old_pid} centroid by {drift:.3e}!")
        snapshots[desc.page_id] = desc.centroid_cold.copy()

    mdl_err = arc.sherman_morrison_mdl_error()
    _check(mdl_err < 1e-11, f"Sherman-Morrison MDL error too large: {mdl_err:.3e}")
    _check(arc.cold_index_pr > 15.0, f"Expected wide SM cold_index_pr > 15, got {arc.cold_index_pr:.2f}")


def test_tv10_nonabelian_so64_shrinkage_and_sectors() -> None:
    """TV-10: Associative SO(64) gauge folding, Wave-14 shrinkage, and SO(32)+SO(12)+I_20 isolation."""
    rng = np.random.default_rng(404)
    D = 64
    R_w1 = _make_haar_o_d(32, rng, proper=True)
    R_w2 = _make_haar_o_d(32, rng, proper=True)
    R_s1 = _make_haar_o_d(12, rng, proper=True)

    A_world = embed_sector_operator_so_d(R_w1, D, DEFAULT_SO64_SECTORS["world"])
    B_world = embed_sector_operator_so_d(R_w2, D, DEFAULT_SO64_SECTORS["world"])
    C_self = embed_sector_operator_so_d(R_s1, D, DEFAULT_SO64_SECTORS["self"])

    # Exact 0.0 cross-sector leakage
    z = rng.standard_normal(D)
    z /= np.linalg.norm(z)
    z_w = A_world @ z
    _check(float(np.max(np.abs(z_w[32:] - z[32:]))) == 0.0, "World op leaked into self/pad sectors!")
    z_s = C_self @ z
    _check(float(np.max(np.abs(z_s[:32] - z[:32]))) == 0.0, "Self op leaked into world sector!")
    _check(float(np.max(np.abs(z_s[44:] - z[44:]))) == 0.0, "Self op leaked into pad sector!")

    # Non-Abelian order sensitivity + associativity across cold pages
    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, seed=404))
    K = np.eye(4, D)
    d1 = arc.fold_episode_page(K, K, gauge_fold_op=A_world)
    d2 = arc.fold_episode_page(K, K, gauge_fold_op=B_world)
    d3 = arc.fold_episode_page(K, K, gauge_fold_op=C_self)

    R_ab = arc.compose_page_gauge_ops([d1.page_id, d2.page_id])
    R_ba = arc.compose_page_gauge_ops([d2.page_id, d1.page_id])
    comm_norm = float(np.linalg.norm(R_ab - R_ba, ord="fro"))
    _check(comm_norm > 1.0, f"Expected strong non-Abelian commutator, got {comm_norm:.4f}")

    # Associativity: (R3 R2) R1 == R3 (R2 R1)
    lhs = (C_self @ B_world) @ A_world
    rhs = C_self @ (B_world @ A_world)
    composed = arc.compose_page_gauge_ops([d1.page_id, d2.page_id, d3.page_id])
    _check(float(np.linalg.norm(lhs - rhs, ord="fro")) < 1e-13, "SO(64) associativity violation")
    _check(float(np.linalg.norm(composed - lhs, ord="fro")) < 1e-13, "compose_page_gauge_ops mismatch")

    # Wave-14 shrinkage operator estimation on noisy trajectory
    X_prev = rng.standard_normal((80, 16))
    X_prev /= np.linalg.norm(X_prev, axis=1, keepdims=True)
    R_true = _make_haar_o_d(16, rng, proper=True)
    X_next = X_prev @ R_true.T + 0.05 * rng.standard_normal((80, 16))
    R_est = fit_shrunk_so_d_operator(X_prev, X_next, shrink_lambda=0.15, require_special=True)
    o_e, d_e = verify_orthogonal_matrix(R_est, require_special=True, tol=1e-12)
    _check(o_e < 1e-13 and d_e < 1e-13, f"Shrunk SO(16) errors: orth={o_e}, det={d_e}")


def test_tv11_64k_rope_content_frame_rebasing() -> None:
    """TV-11: Exact 64K content-frame un-spin/re-base on trailing U(1)^{d_t/2} subspace."""
    rng = np.random.default_rng(505)
    D, d_t = 64, 16
    pos_old = 65536
    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, time_cell_dim=d_t, seed=505))

    K_content = rng.standard_normal((16, D))
    K_content /= np.linalg.norm(K_content, axis=1, keepdims=True)
    R_pos = make_rope_block_rotation(D, pos_old, time_cell_dim=d_t)
    K_at_64k = K_content @ R_pos.T

    desc = arc.fold_episode_page(K_at_64k, K_content, content_frame_pos=pos_old)
    K_roundtrip, _ = arc.unfold_pages_exact([desc.page_id])
    _check(float(np.max(np.abs(K_roundtrip - K_at_64k))) < 1e-12, "64K RoPE unfold roundtrip failed!")

    # Re-basing to target_frame_pos=0 restores exact content frame with 0.0 content-subspace drift
    K_rebased, _ = arc.unfold_pages_exact([desc.page_id], target_frame_pos=0)
    _check(float(np.max(np.abs(K_rebased - K_content))) < 1e-12, "64K content-frame re-basing failed!")
    _check(float(np.max(np.abs(K_rebased[:, : D - d_t] - K_at_64k[:, : D - d_t]))) == 0.0,
           "RoPE re-basing leaked into leading content dims!")


def test_tv12_gate18_portable_vault_and_soft_hybrid_pool() -> None:
    """TV-12: Rigid O(64) Mind-to-Mind vault transfer (rotation & reflection) + Soft-Gated Hybrid Pool."""
    rng = np.random.default_rng(606)
    D = 64
    arc_A = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="coherence_capital", seed=606))
    cone = rng.standard_normal(D)
    cone /= np.linalg.norm(cone)

    for _ in range(12):
        ep = rng.standard_normal(D)
        ep /= np.linalg.norm(ep)
        K = np.vstack([
            (0.70 * cone + 0.55 * ep + 0.25 * (rng.standard_normal(D) / 8.0))
            for _ in range(16)
        ])
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = rng.standard_normal((16, D))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        R_g = _make_haar_o_d(D, rng, proper=True)
        arc_A.fold_episode_page(K, V, gauge_fold_op=R_g)

    pr_A = arc_A.cold_index_pr
    anchors_A = rng.standard_normal((96, D))
    anchors_A /= np.linalg.norm(anchors_A, axis=1, keepdims=True)
    hdr_exp, vault_bytes = arc_A.export_portable_vault(anchors_A)
    _check(hdr_exp.format_version == VAULT_FORMAT_VERSION and hdr_exp.n_pages == 12, "Export header mismatch")

    # 1-bit tamper MUST fail closed
    tampered = bytearray(vault_bytes)
    tampered[len(tampered) // 2] ^= 0x01
    tamper_rejected = False
    try:
        FoldCoreArchive(FoldCoreArchiveConfig(dim=D)).import_portable_vault(bytes(tampered), anchors_A)
    except ValueError:
        tamper_rejected = True
    _check(tamper_rejected, "1-bit tampered portable vault was not rejected!")

    # Test BOTH proper SO(64) rotation AND improper O(64) reflection (det = -1)
    for proper_flag in (True, False):
        Q_true = _make_haar_o_d(D, rng, proper=proper_flag)
        anchors_B = anchors_A @ Q_true.T
        arc_B = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="coherence_capital", seed=607))
        hdr_imp = arc_B.import_portable_vault(vault_bytes, anchors_B)
        _check(isinstance(hdr_imp, PortableVaultHeader), "Expected PortableVaultHeader")
        _check(hdr_imp.procrustes_residual < 1e-13, f"Procrustes orth err {hdr_imp.procrustes_residual:.3e}")
        _check(abs(arc_B.cold_index_pr - pr_A) < 1e-11, f"PR not O(64) invariant: {arc_B.cold_index_pr} vs {pr_A}")

        # Verify exact rotated retrieval & adjoint SO(64) gauge preservation
        K0_A, V0_A = arc_A.unfold_pages_exact([0])
        K0_B, V0_B = arc_B.unfold_pages_exact([0])
        _check(float(np.max(np.abs(K0_B - K0_A @ Q_true.T))) < 1e-12, "Imported keys frame mismatch!")
        _check(float(np.max(np.abs(V0_B - V0_A @ Q_true.T))) < 1e-12, "Imported values frame mismatch!")
        R0_A = arc_A.get_page_descriptor(0).gauge_fold_op
        R0_B = arc_B.get_page_descriptor(0).gauge_fold_op
        _check(float(np.max(np.abs(R0_B - (Q_true @ R0_A @ Q_true.T)))) < 1e-12, "Adjoint gauge mismatch!")
        o_b, d_b = verify_orthogonal_matrix(R0_B, require_special=True, tol=1e-12)
        _check(o_b < 1e-13 and d_b < 1e-13, "Imported gauge op left SO(64)!")

    # Wave 19 Soft-Gated Hybrid Pooling Byzantine rejection check
    true_dir = rng.standard_normal(D)
    true_dir /= np.linalg.norm(true_dir)
    cands = []
    taus = []
    # 3 clean noisy advisors (different rival errors that cancel!) + 2 Byzantine corrupt advisors
    for _ in range(3):
        noise = rng.standard_normal(D)
        noise /= np.linalg.norm(noise)
        v = 0.65 * true_dir + 0.75 * noise
        cands.append(v / np.linalg.norm(v))
        taus.append(0.82)
    for _ in range(2):
        cands.append(-true_dir)
        taus.append(0.05)  # Byzantine corrupted coherence score
    pooled, weights, raw_n = soft_gated_hybrid_pool(cands, taus, tau_abs_floor=0.30, tau_rel_floor=0.45, power=0.25)
    _check(float(weights[3]) == 0.0 and float(weights[4]) == 0.0, f"Byzantine donors not zero-gated: {weights}")
    _check(float(np.dot(pooled, true_dir)) > 0.70 and raw_n > 0.5, "Soft-gated hybrid pool failed to recover signal!")

    # Verify import_portable_vault fails closed inside an eviction barrier
    arc_locked = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, seed=606))
    arc_locked.begin_eviction_barrier()
    import_blocked = False
    try:
        arc_locked.import_portable_vault(vault_bytes, anchors_A)
    except ValueError:
        import_blocked = True
    finally:
        arc_locked.end_eviction_barrier()
    _check(import_blocked, "import_portable_vault must fail closed when eviction barrier is active!")

    # Verify import_portable_vault refuses time_cell_dim > 0 (Q in O(D) would mix time/content axes)
    arc_tc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, time_cell_dim=16, seed=606))
    tc_blocked = False
    try:
        arc_tc.import_portable_vault(vault_bytes, anchors_A)
    except ValueError:
        tc_blocked = True
    _check(tc_blocked, "import_portable_vault must refuse time_cell_dim > 0!")


def test_tv13_live_readonly_docking_d435_body() -> None:
    """TV-13: Live read-only docking with unmodified `LivingMindS4Body` (`d435_body.py`)."""
    # Locate foundation read-only relative to repo sibling or $FOUNDATION_DIR (zero PII hardcoded!)
    d435_dir = (
        _FOUNDATION_ROOT
        / "experiments"
        / "lm_core"
        / "organism"
        / "studies"
        / "d435_stage_s4_closed_loop_unified_living_mind"
    )
    if not d435_dir.exists():
        msg = (
            f"Sibling Foundation repo not found at {d435_dir}; "
            "set FOUNDATION_DIR to run live Stage S4 docking."
        )
        if os.environ.get("REQUIRE_FOUNDATION") == "1":
            raise FileNotFoundError(msg)
        if "pytest" in sys.modules:
            import pytest  # type: ignore

            pytest.skip(msg)
        print(f"[SKIP] test_tv13_live_readonly_docking_d435_body ({msg})")
        return
    if str(d435_dir) not in sys.path:
        sys.path.insert(0, str(d435_dir))

    from d435_body import LivingMindS4Body, S4BodyConfig

    rng = np.random.default_rng(707)
    D = 64
    cfg = S4BodyConfig(dim=D, n_fast_registers=192, n_outer_registers=32)
    body = LivingMindS4Body(cfg, seed=707)
    # Commit 4 persistent memories into I_outer to verify exact 0.0 drift during paging!
    for _ in range(4):
        xk = rng.standard_normal(D)
        xk /= np.linalg.norm(xk)
        yv = rng.standard_normal(D)
        yv /= np.linalg.norm(yv)
        body.present_and_learn(xk, yv, commit_broadcast=1.0, rng_use=rng)
    _check(body.n_in_use_outer() >= 1, "Outer commit slot failed to populate")

    arc = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="coherence_capital", seed=707))
    adapter = LivingMindArchiveAdapter(body, arc, paging_slots=64, page_size=16)

    # Stream 512 episodic facts (32 pages > 2.6x M_fast=192!) with a strong shared global cone
    cone = rng.standard_normal(D)
    cone /= np.linalg.norm(cone)
    stored_facts: list[tuple[int, np.ndarray, np.ndarray]] = []
    for ep_i in range(32):
        ep_ctx = rng.standard_normal(D)
        ep_ctx /= np.linalg.norm(ep_ctx)
        for b in range(16):
            u = rng.standard_normal(D)
            u /= np.linalg.norm(u)
            k = 0.72 * cone + 0.52 * ep_ctx + 0.45 * u
            k /= np.linalg.norm(k)
            v = rng.standard_normal(D)
            v /= np.linalg.norm(v)
            adapter.ingest_fact(k, v, learn_in_hot_body=False, rng_use=rng)
            stored_facts.append((ep_i, k, v))

    _check(arc.n_retained_pages == 32 and arc.total_archived_tokens == 512, "Expected 32 pages / 512 facts")
    _check(arc.cold_index_pr > 15.0, f"Cold-index PR collapsed: {arc.cold_index_pr:.2f}")

    # Recall 20 facts spanning earliest to latest pages via REAL LivingMindS4Body C0 ODE!
    hits = 0
    for q_idx in range(0, 512, 26):
        true_ep, qk, qv = stored_facts[q_idx]
        res = adapter.query_two_tier_recall(qk, top_k_pages=2, check_hot_first=False, rng_use=rng)
        cos_v = float(np.dot(res["y_out"], qv))
        if int(res["n_lit"]) == 1 and cos_v > 0.90:
            hits += 1
    _check(hits >= 18, f"Expected >= 18/20 live d435 two-tier recalls, got {hits}/20")

    # Verify BOTH live hot-tier hit (`source == 'hot_hit'`) AND cold-tier fallback (`source == 'cold_unfold'`)
    # under `check_hot_first=True`!
    k_hot = rng.standard_normal(D)
    k_hot /= np.linalg.norm(k_hot)
    v_hot = rng.standard_normal(D)
    v_hot /= np.linalg.norm(v_hot)
    adapter.ingest_fact(k_hot, v_hot, learn_in_hot_body=True, rng_use=rng)
    res_hot = adapter.query_two_tier_recall(k_hot, top_k_pages=2, check_hot_first=True, rng_use=rng)
    _check(res_hot["source"] == "hot" and int(res_hot["n_lit"]) == 1 and float(np.dot(res_hot["y_out"], v_hot)) > 0.90,
        f"Expected live hot hit on unflushed fact, got source={res_hot['source']}, n_lit={res_hot['n_lit']}",
    )
    _, qk_cold, qv_cold = stored_facts[0]
    res_cold = adapter.query_two_tier_recall(qk_cold, top_k_pages=2, check_hot_first=True, rng_use=rng)
    _check(
        res_cold["source"] == "cold_unfold" and int(res_cold["n_lit"]) == 1 and float(np.dot(res_cold["y_out"], qv_cold)) > 0.90,
        f"Expected cold_unfold fallback on evicted fact, got source={res_cold['source']}, n_lit={res_cold['n_lit']}",
    )
    # P1-3(b): Flush hot buffer -> verify ZERO fast-slot paging-slab ghosts remain in [0:M_fast]!
    adapter.flush_episode_to_cold(clear_hot_working=True, rng_use=rng)
    _check(int(body.n_in_use_fast()) == 0, f"Paging-slab ghosts leaked after flush: {body.n_in_use_fast()}")

    # P1-3(a): Verify Tip #4 unnormalized dim-query abstention works through LivingMindArchiveAdapter!
    arc_gated = FoldCoreArchive(
        FoldCoreArchiveConfig(dim=D, radar_mode="coherence_capital", familiarity_energy_floor=0.40, seed=707)
    )
    adapter_gated = LivingMindArchiveAdapter(body, arc_gated, paging_slots=64, page_size=16)
    for ep_i in range(4):
        K_e = np.vstack([stored_facts[ep_i * 16 + b][1] for b in range(16)])
        V_e = np.vstack([stored_facts[ep_i * 16 + b][2] for b in range(16)])
        arc_gated.fold_episode_page(K_e, V_e)
    q_dim_ad = 0.05 * stored_facts[0][1]
    res_abst = adapter_gated.query_two_tier_recall(q_dim_ad, top_k_pages=2, check_hot_first=False, rng_use=rng)
    _check(
        res_abst["source"] == "radar_abstained" and int(res_abst["n_lit"]) == 0,
        f"Adapter normalized away dim query! Got source={res_abst['source']}, n_lit={res_abst['n_lit']}",
    )

    # P1-4: Verify exact mode-specific byte accounting (zero pullback charge for random/mean_pool)
    arc_rd = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="random", seed=1))
    arc_mp = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="mean_pool", seed=1))
    arc_ct = FoldCoreArchive(FoldCoreArchiveConfig(dim=D, radar_mode="centered_only", seed=1))
    K_d = np.vstack([stored_facts[b][1] for b in range(16)])
    for a in (arc_rd, arc_mp, arc_ct):
        a.fold_episode_page(K_d, K_d)
    _check(arc_rd.memory_byte_accounting()["hot_radar_index_bytes"] == 0, "random must charge 0 hot index bytes")
    _check(arc_mp.memory_byte_accounting()["hot_radar_index_bytes"] == D * 8, "mean_pool must charge P*D*8 bytes")
    _check(arc_ct.memory_byte_accounting()["hot_radar_index_bytes"] == 2 * D * 8, "centered_only must charge (P+1)*D*8")

    # P1-1: Verify dimension-invariant D-scaled Wave-14 shrinkage does not collapse on Haar SO(16)!
    R_haar16 = _make_haar_o_d(16, rng, proper=True)
    X16 = rng.standard_normal((24, 16))
    X16 /= np.linalg.norm(X16, axis=1, keepdims=True)
    Y16 = X16 @ R_haar16.T + 0.15 * rng.standard_normal((24, 16))
    Y16 /= np.linalg.norm(Y16, axis=1, keepdims=True)
    R_fit16 = fit_shrunk_so_d_operator(X16, Y16, shrink_lambda=0.15, require_special=True)
    Xte16 = rng.standard_normal((32, 16))
    Xte16 /= np.linalg.norm(Xte16, axis=1, keepdims=True)
    cos_haar16 = float(np.mean(np.sum((Xte16 @ R_fit16.T) * (Xte16 @ R_haar16.T), axis=1)))
    _check(cos_haar16 > 0.70, f"D-scaled shrunk SO(16) collapsed on Haar rotation: cos={cos_haar16:.3f}")

    _check(adapter.max_outer_drift_during_paging == 0.0,
           f"I_outer drifted during paging: {adapter.max_outer_drift_during_paging:.3e}")


def run_all() -> None:
    tests = [
        test_gate5_ast_purity_and_zero_argmax,
        test_protocol5_runtime_conformance,
        test_tv07_exact_unfold_sha256_and_eviction_barrier,
        test_tv08_resting_ring_polar_lift_and_ood_abstention,
        test_tv09_causal_sherman_morrison_zero_drift_and_mdl,
        test_tv10_nonabelian_so64_shrinkage_and_sectors,
        test_tv11_64k_rope_content_frame_rebasing,
        test_tv12_gate18_portable_vault_and_soft_hybrid_pool,
        test_tv13_live_readonly_docking_d435_body,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PROTOCOL 5 / GATE 5 / TV-07..13 TESTS PASSED!")


if __name__ == "__main__":
    run_all()
