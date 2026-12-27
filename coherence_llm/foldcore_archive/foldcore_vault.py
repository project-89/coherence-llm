"""
Pure-Physics `FoldCoreArchive` (Organ 12: `ARCHIVE`, Protocol 5 of `living-mind v0.1`).

Integrates all cross-track geometric laws from `Foundation` Modules 18, 20-26, Waves 14/16-A/18/19,
and `zero_nn` (`EXP-NEXT-14..18`):
  1. Lossless two-tier Hot/Cold virtual memory with hard eviction barriers around settling
     ticks (`t_stop`) and bit-exact `SHA-256`-verified reversible unfold/refold.
  2. Cold-Index Coherence Capital Radar (`PR(G_cold)` anti-collapse) supporting BOTH:
     - Batch Clock `C3` consolidation (`coherence_capital`: causal bath mean removal +
       ridge-regularized symmetric pullback + anchored `C_p` spherical repulsion), AND
     - Streaming zero-drift Causal Burg-Sherman-Morrison `O(D^2)` online precision updates
       (`causal_sherman_morrison`: exact `0.0` drift on previously archived centroids +
       exact Matrix Determinant Lemma information gain `log(1 + u^T P_{t-1} u)`).
  3. Zero-`argmax` physical `C0` Stuart-Landau + lit-only lateral-inhibition + refractory
     inhibition-of-return radar waves initialized on a strictly positive Resting Ring
     (`r_rest = 0.025, sigma_gap = 0.010`, Wave 19 Thm 1) with **Polar-Hemisphere Lift**
     `z_tilde = (z (+) e_pole) / sqrt(2)` eliminating nematic `+/-p` antipodal sign collisions,
     and **unnormalized energy / confidence gating** preserving genuine physical abstention
     (`n_lit == 0`) on out-of-distribution / noise queries.
  4. Associative non-Abelian `SO(D)` gauge-folded pages (`R_super`, Modules 23-26),
     Wave-14 shrinkage (`lambda = 0.15`) + exact polar `SO(D)` empirical operator estimation,
     and orthogonal multi-sector support (`SO(32)_world (+) SO(12)_self (+) I_20`, exact `0.0`
     cross-sector leakage).
  5. Gate 18 rigid `O(D)` Procrustes Mind-to-Mind portable vault export/import
     (`platonic-vault-v1`, zero `pickle`, `<f8` + `SHA-256`, adjoint `R_B = Q R_A Q^T`)
     + Soft-Gated Hybrid Multi-Vault/Multi-Page Pooling (Wave 19 Thm 2).
  6. Live read-only docking adapter (`LivingMindArchiveAdapter`) bridging unmodified
     Stage S4/S5 `LivingMindS4Body` / `LivingMindS5Body` (`d435_body.py` / `d436_body.py`)
     hot registers to unbounded Cold episodes (verifying `0.0` `I_outer` & `wire.live_om_a` drift).

STRICT AST PURITY INVARIANT (Integration Contract §3.1 & §5.2 Gate 5):
  - Pure stdlib + NumPy ONLY (zero `torch`, zero `scipy`, zero `pickle`, zero bare `assert`).
  - LITERAL ZERO `argmax`, `argmin`, `argsort`, `argpartition`, `partition`, `sorted`,
    `max(..., key=)`, `min(..., key=)`, or manual max-index selection loops!
"""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .contracts import (
    ArchivePageDescriptor,
    Float64Array,
    PortableVaultHeader,
    _require,
)
from .organism import OrganismSnapshot
from .organism_codec import OrganismBank, OrganismEncoding
from .path_transport import AffineGaugePacket, PathManifest, fold_packets
from .portable_o_d_codec import (
    VAULT_FORMAT_VERSION,
    compute_anchor_gram_sha256,
    compute_anchor_rank_and_cond,
    decode_portable_vault_bytes,
    encode_portable_vault_bytes,
    fit_orthogonal_procrustes,
    verify_orthogonal_matrix,
)

# Canonical default sector layout matching EXP-NEXT-18 (`SO(32)_world (+) SO(12)_self (+) I_20`)
DEFAULT_SO64_SECTORS: Mapping[str, tuple[int, int]] = {
    "world": (0, 32),
    "self": (32, 44),
    "pad": (44, 64),
}


def _unit_vec(v: Float64Array) -> Float64Array:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / n


def _row_unit_normalize(X: Float64Array) -> Float64Array:
    arr = np.asarray(X, dtype=np.float64)
    _require(arr.ndim == 2, f"Expected 2D array, got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = arr / safe
    return np.where(norms > 1e-12, out, 0.0)


def polar_hemisphere_lift(z: Float64Array) -> Float64Array:
    """
    Isometric polar-hemisphere lift `S^{D-1} -> S^D`:
      `z_tilde = (z (+) [1.0]) / sqrt(2)` for non-zero inputs; exact zero vector maps to `0`.
    Maps `<z_1, z_2> in [-1, 1]` bijectively onto `<z_tilde_1, z_tilde_2> = (1 + <z_1, z_2>) / 2 in [0, 1]`,
    eliminating antipodal `+/-p` sign ambiguity in even-power nematic `C0` oscillator drives
    without fabricating spurious pole energy on zero inputs!
    Works for both 1D `(D,)` and 2D `(N, D)` arrays.
    """
    arr = np.asarray(z, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        if n <= 1e-12:
            return np.zeros(arr.shape[0] + 1, dtype=np.float64)
        u = arr / n
        out = np.empty(u.shape[0] + 1, dtype=np.float64)
        out[:-1] = u * inv_s2
        out[-1] = inv_s2
        return out
    _require(arr.ndim == 2, f"Expected 1D or 2D array, got {arr.shape}")
    norms = np.linalg.norm(arr, axis=1)
    active = norms > 1e-12
    U = _row_unit_normalize(arr)
    out = np.zeros((U.shape[0], U.shape[1] + 1), dtype=np.float64)
    out[:, :-1] = U * inv_s2
    out[:, -1] = np.where(active, inv_s2, 0.0)
    return out


def polar_hemisphere_unlift(z_lifted: Float64Array) -> Float64Array:
    """Exact inverse of `polar_hemisphere_lift` back onto `S^{D-1}`."""
    arr = np.asarray(z_lifted, dtype=np.float64)
    if arr.ndim == 1:
        _require(arr.shape[0] >= 3, f"Invalid lifted vector shape: {arr.shape}")
        return _unit_vec(arr[:-1])
    _require(arr.ndim == 2 and arr.shape[1] >= 3, f"Invalid lifted matrix shape: {arr.shape}")
    return _row_unit_normalize(arr[:, :-1])


def _page_content_sha256(
    keys: Float64Array,
    values: Float64Array,
    gauge_fold_op: Float64Array,
    content_frame_pos: int,
    gauge_fold_offset: Optional[Float64Array] = None,
) -> str:
    """Canonical SHA-256 fingerprint of exact page tensors + gauge operator + frame offset."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(keys, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(gauge_fold_op, dtype="<f8").tobytes())
    h.update(int(content_frame_pos).to_bytes(8, byteorder="little", signed=True))
    if gauge_fold_offset is not None:
        h.update(b"foldcore-affine-v1")
        h.update(np.ascontiguousarray(gauge_fold_offset, dtype="<f8").tobytes())
    return h.hexdigest()


def polar_project_so_d(M: Float64Array, *, require_special: bool = True) -> Float64Array:
    """Exact SVD polar projection onto `SO(D)` (or `O(D)` if `require_special=False`)."""
    A = np.asarray(M, dtype=np.float64)
    _require(A.ndim == 2 and A.shape[0] == A.shape[1] and A.shape[0] >= 2, f"Invalid matrix shape: {A.shape}")
    U, _, Vt = np.linalg.svd(A, full_matrices=True)
    R = U @ Vt
    if require_special and float(np.linalg.det(R)) < 0.0:
        U_fix = U.copy()
        U_fix[:, -1] *= -1.0
        R = U_fix @ Vt
    return np.ascontiguousarray(R, dtype=np.float64)


def fit_shrunk_so_d_operator(
    X_prev: Float64Array,
    X_next: Float64Array,
    *,
    shrink_lambda: float = 0.15,
    require_special: bool = True,
) -> Float64Array:
    """
    Wave-14 dimension-invariant shrinkage (`lambda ~= 0.15`) + exact SVD polar projection onto `SO(D)`:
      `M_lam = (1 - lambda) * (D / N) * (X_next^T X_prev) + lambda * I_D`, `R = Polar(M_lam)`.
    Scaling the cross-covariance by `D / N` matches the `O(1)` singular-value scale of `I_D`
    for isotropic unit-sphere trajectories so `lambda` is an exact dimension-invariant blend
    weight at every ambient dimension `D`, preventing finite-window Procrustes overfitting while
    maintaining exact machine-precision isometry (`||R^T R - I||_F < 1e-13`).
    """
    Xp = np.asarray(X_prev, dtype=np.float64)
    Xn = np.asarray(X_next, dtype=np.float64)
    _require(Xp.ndim == 2 and Xn.ndim == 2 and Xp.shape == Xn.shape and Xp.shape[0] >= 1,
             f"Invalid transition pair shapes: {Xp.shape} vs {Xn.shape}")
    _require(bool(np.all(np.isfinite(Xp))) and bool(np.all(np.isfinite(Xn))), "Non-finite transition vectors")
    lam = float(shrink_lambda)
    _require(0.0 <= lam <= 1.0, f"shrink_lambda must be in [0, 1], got {lam}")
    N, D = int(Xp.shape[0]), int(Xp.shape[1])
    cov = (float(D) / float(N)) * (Xn.T @ Xp)
    M_lam = (1.0 - lam) * cov + lam * np.eye(D, dtype=np.float64)
    return polar_project_so_d(M_lam, require_special=require_special)


def embed_sector_operator_so_d(
    R_sec: Float64Array,
    ambient_dim: int,
    sector_slice: tuple[int, int],
) -> Float64Array:
    """
    Embed a sector operator `R_sec in SO(d_sec)` (or `O(d_sec)` if parity slot available)
    strictly inside `sector_slice = (lo, hi)` of `SO(ambient_dim)`, leaving all outside
    sectors identically `I` (exact `0.0` cross-sector leakage!).
    """
    D = int(ambient_dim)
    lo, hi = int(sector_slice[0]), int(sector_slice[1])
    d_sec = hi - lo
    _require(0 <= lo < hi <= D, f"Invalid sector_slice {(lo, hi)} for ambient_dim={D}")
    R_s = np.asarray(R_sec, dtype=np.float64)
    _require(R_s.shape == (d_sec, d_sec), f"R_sec shape {R_s.shape} != ({d_sec}, {d_sec})")
    verify_orthogonal_matrix(R_s, require_special=False, tol=1e-10)

    R_amb = np.eye(D, dtype=np.float64)
    R_amb[lo:hi, lo:hi] = R_s
    det_s = float(np.linalg.det(R_s))
    if det_s < 0.0:
        # Parity-pad on the first pad coordinate outside the sector so det(R_amb) == +1
        pad_idx = hi if hi < D else (lo - 1 if lo > 0 else -1)
        _require(pad_idx >= 0, "Cannot parity-pad O(D) reflection with det=-1 when sector fills all D dims")
        R_amb[pad_idx, pad_idx] = -1.0
    verify_orthogonal_matrix(R_amb, require_special=True, tol=1e-10)
    return np.ascontiguousarray(R_amb, dtype=np.float64)


def compose_so_d_chain(ops: Sequence[Float64Array], dim: int) -> Float64Array:
    """Associatively compose a sequence of `SO(D)` operators `R_T @ ... @ R_1`."""
    R_acc = np.eye(int(dim), dtype=np.float64)
    for op in ops:
        verify_orthogonal_matrix(op, require_special=True, tol=1e-10)
        R_acc = np.asarray(op, dtype=np.float64) @ R_acc
    return np.ascontiguousarray(R_acc, dtype=np.float64)


def soft_gated_hybrid_pool(
    candidates: Sequence[Float64Array],
    coherence_scores: Sequence[float],
    *,
    tau_abs_floor: float = 0.30,
    tau_rel_floor: float = 0.45,
    power: float = 0.25,
) -> tuple[Float64Array, Float64Array, float]:
    """
    Wave 19 Thm 2 Soft-Gated Hybrid Pooling (zero `argmax`/`sort`!):
      - Low pass-gate `tau_i >= max(tau_abs_floor, tau_rel_floor * tau_peak)` drops
        corrupt / Byzantine sources cleanly (`w_i = 0.0`),
      - Soft near-equal weighting `w_i proportional to tau_i^power` (small `power <= 0.5`,
        avoiding destructive `tau^4` over-concentration) preserves cross-source rival
        error cancellation!

    Returns `(pooled_unit_vec, weights, raw_unnormalized_norm)`.
    Note: `raw_unnormalized_norm` is returned explicitly so callers can gate uncertainty
    BEFORE unit-normalizing!
    """
    _require(len(candidates) >= 1 and len(candidates) == len(coherence_scores),
             "candidates and coherence_scores must be non-empty and equal length")
    taus = np.asarray(coherence_scores, dtype=np.float64)
    _require(np.all(np.isfinite(taus)), "Non-finite coherence score in soft_gated_hybrid_pool")
    # Scalar max (not argmax/index selection!) for relative threshold gate
    tau_peak = float(np.max(taus))
    thresh = float(tau_abs_floor)
    rel_th = float(tau_rel_floor) * tau_peak
    if rel_th > thresh:
        thresh = rel_th

    keep = taus >= thresh
    if not bool(np.any(keep)):
        d_out = np.asarray(candidates[0], dtype=np.float64).shape
        return np.zeros(d_out, dtype=np.float64), np.zeros(len(candidates), dtype=np.float64), 0.0

    raw_w = np.where(keep, np.power(np.maximum(taus, 1e-12), float(power)), 0.0)
    w_sum = float(np.sum(raw_w))
    weights = raw_w / (w_sum if w_sum > 1e-12 else 1.0)

    acc = np.zeros_like(np.asarray(candidates[0], dtype=np.float64), dtype=np.float64)
    for idx, cand in enumerate(candidates):
        wi = float(weights[idx])
        if wi > 0.0:
            acc = acc + wi * np.asarray(cand, dtype=np.float64)
    raw_norm = float(np.linalg.norm(acc))
    if raw_norm <= 1e-12:
        return np.zeros_like(acc, dtype=np.float64), weights, 0.0
    return acc / raw_norm, weights, raw_norm


def verified_hybrid_vault_pool(
    candidates: Sequence[Float64Array],
    geometric_taus: Sequence[float],
    *,
    grounded_probe_scores: Optional[Sequence[float]] = None,
    allow_untrusted_pooling: bool = False,
    tau_abs_floor: float = 0.35,
    tau_rel_floor: float = 0.45,
    probe_abs_floor: float = 0.20,
    power: float = 0.25,
) -> tuple[Float64Array, Float64Array, float]:
    """
    Fail-closed Multi-Vault Pooling with Grounded Semantic Probe Verification
    (Closes Contract §5.2 Gate 3 `tau_m` trust-boundary blind spots & Wave 20 clean-anchor defense):

      - Anchor-only geometric alignment `tau_m = max(0, 1 - anchor_rel_err)` detects
        overdetermined noisy/permuted anchor misalignment, NOT clean-anchor semantic poisoning,
        rank-deficient imports, or unaligned imports.
      - Therefore multi-vault pooling MUST provide `grounded_probe_scores` (`sigma_m` in `[0, 1]`,
        measured on disjoint grounded verification queries per imported vault) UNLESS the
        caller explicitly sets `allow_untrusted_pooling=True` for pre-trusted internal pools!
      - When `grounded_probe_scores` are provided, any vault with `sigma_m < probe_abs_floor` is
        zeroed BEFORE computing the relative geometric threshold `tau_peak`, and surviving vaults
        are weighted by their geometric `tau_m` inside Wave 19 Soft-Gated Hybrid Pooling
        (`power <= 0.5`), avoiding double-flooring finite-probe noise while cleanly rejecting
        clean-anchor Byzantine, unaligned, and misaligned vaults.
    """
    _require(
        len(candidates) >= 1 and len(candidates) == len(geometric_taus),
        "candidates and geometric_taus must be non-empty and equal length",
    )
    taus = np.asarray(geometric_taus, dtype=np.float64)
    _require(bool(np.all(np.isfinite(taus))), "Non-finite geometric_tau in verified_hybrid_vault_pool")
    _require(
        bool(np.all((taus >= 0.0) & (taus <= 1.0))),
        "geometric_taus must lie in [0.0, 1.0]",
    )
    if grounded_probe_scores is None:
        _require(
            bool(allow_untrusted_pooling),
            "Multi-vault pooling requires grounded_probe_scores (anchor-only tau_m is NOT a trust gate; "
            "pass allow_untrusted_pooling=True only for explicitly pre-trusted sources)",
        )
        return soft_gated_hybrid_pool(
            candidates,
            geometric_taus,
            tau_abs_floor=tau_abs_floor,
            tau_rel_floor=tau_rel_floor,
            power=power,
        )

    _require(
        len(grounded_probe_scores) == len(candidates),
        "grounded_probe_scores length must match candidates",
    )
    sigmas = np.asarray(grounded_probe_scores, dtype=np.float64)
    _require(bool(np.all(np.isfinite(sigmas))), "Non-finite probe score in verified_hybrid_vault_pool")
    _require(
        bool(np.all((sigmas >= 0.0) & (sigmas <= 1.0))),
        "grounded_probe_scores must lie in [0.0, 1.0]",
    )
    floor = float(probe_abs_floor)
    _require(
        math.isfinite(floor) and (0.0 < floor <= 1.0),
        f"probe_abs_floor={floor} must satisfy 0.0 < probe_abs_floor <= 1.0",
    )
    pass_idx = [i for i in range(len(candidates)) if float(sigmas[i]) >= floor]
    if len(pass_idx) == 0:
        d_out = np.asarray(candidates[0], dtype=np.float64).shape
        return np.zeros(d_out, dtype=np.float64), np.zeros(len(candidates), dtype=np.float64), 0.0

    sub_cands = [candidates[i] for i in pass_idx]
    sub_taus = [float(taus[i]) for i in pass_idx]
    pooled, sub_w, raw_norm = soft_gated_hybrid_pool(
        sub_cands,
        sub_taus,
        tau_abs_floor=tau_abs_floor,
        tau_rel_floor=tau_rel_floor,
        power=power,
    )
    full_w = np.zeros(len(candidates), dtype=np.float64)
    for loc_i, orig_i in enumerate(pass_idx):
        full_w[orig_i] = float(sub_w[loc_i])
    return pooled, full_w, raw_norm


def make_rope_block_rotation(
    dim: int,
    pos_delta: int,
    *,
    time_cell_dim: int = 0,
    base: float = 10000.0,
) -> Float64Array:
    """
    Construct exact block-diagonal `U(1)^{d_t/2}` RoPE / cyclic time-cell rotation
    acting ONLY on the trailing `time_cell_dim` coordinates (preserving the leading
    `dim - time_cell_dim` content coordinates identically as `I`).
    """
    D = int(dim)
    dt = int(time_cell_dim)
    _require(dt >= 0 and dt <= D and (dt % 2 == 0), f"Invalid time_cell_dim={dt} for dim={D}")
    R = np.eye(D, dtype=np.float64)
    if dt == 0 or int(pos_delta) == 0:
        return R
    start = D - dt
    n_pairs = dt // 2
    for j in range(n_pairs):
        freq = float(base) ** (-2.0 * float(j) / float(dt))
        ang = float(pos_delta) * freq
        c = math.cos(ang)
        s = math.sin(ang)
        i0 = start + 2 * j
        i1 = i0 + 1
        R[i0, i0] = c
        R[i0, i1] = -s
        R[i1, i0] = s
        R[i1, i1] = c
    return R


def _gram_participation_ratio(C: Float64Array) -> float:
    """Exact participation ratio `PR(C C^T) = (Tr G)^2 / ||G||_F^2` on unit rows."""
    arr = np.asarray(C, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0.0
    if arr.shape[0] == 1:
        return 1.0
    U = _row_unit_normalize(arr)
    if U.shape[0] <= U.shape[1]:
        G = U @ U.T
        tr = float(np.trace(G))
        frob_sq = float(np.sum(G * G))
    else:
        S = U.T @ U
        tr = float(np.trace(S))
        frob_sq = float(np.sum(S * S))
    if frob_sq <= 1e-18:
        return 0.0
    return float((tr * tr) / frob_sq)


@dataclass(frozen=True)
class FoldCoreArchiveConfig:
    """Configuration for pure-physics `FoldCoreArchive` (Organ 12: `ARCHIVE`)."""

    dim: int = 64
    # Radar geometry mode (Gate 3 contract default is `"centered_only"`; Gate 23B v2
    # `"coherence_capital"` / `"coherence_capital_nematic"` remain explicit opt-in feature flags
    # until blind confirmatory Gate 23B v2 Seeds 502..506 pass!):
    #   "centered_only"             — default: rank-1 bath mean centering (zero pullback matrix)
    #   "coherence_capital"         — feature-flagged Clock C3 pullback + anchored C_p ascent
    #   "causal_sherman_morrison"   — feature-flagged O(D^2) online Burg-Sherman-Morrison (0 eigh)
    #   "coherence_capital_nematic" — feature-flagged coherence_capital + rank-r subspace sketch
    #   "mean_pool"                 — plain raw mean centroid (ablation exposing PR collapse)
    #   "random"                    — uniform random non-repeating page selection (fair null)
    radar_mode: str = "centered_only"
    pullback_ridge: float = 0.08
    sm_eps0: float = 1.0            # Initial Burg-Sherman-Morrison precision scale P_0 = (1/eps0) I (v0.2.0 live-metric)
    cc_repulsion_steps: int = 8
    cc_repulsion_lambda: float = 0.15
    cc_repulsion_eta: float = 0.12
    sketch_rank: int = 0            # > 0 enables rank-r nematic subspace sketch for mixed pages
    nematic_blend: float = 0.60
    use_polar_lift_sketch: bool = False  # Lift page keys onto S^D before quadratic nematic sketch (breaks +/-v!)
    time_cell_dim: int = 0          # optional trailing U(1)^{d_t/2} RoPE/time-cell subspace
    rope_base: float = 10000.0
    use_polar_lift_drive: bool = True  # Bijective polar-hemisphere overlap (1 + cos)/2 in [0, 1]
    centroid_drive_mode: str = "polar_lift"  # "polar_lift", "relu_cos", or "nematic_abs"
    # Unnormalized confidence/familiarity gating (Tip #4: never normalize away OOD uncertainty!)
    min_query_norm_gate: float = 1e-4
    familiarity_energy_floor: float = 0.0   # > 0 enables physical abstention on low unnormalized energy
    # Zero-argmax, zero-std C0 Stuart-Landau physical radar ODE parameters (Wave 19 Resting Ring!)
    c0_dt: float = 0.05
    c0_steps: int = 90
    c0_mu_recall: float = 0.60
    c0_g_recall: float = 22.0
    c0_gamma_inh: float = 4.5
    c0_theta_lit: float = 0.25
    c0_drive_power: float = 2.0
    c0_sigma_noise: float = 0.004
    c0_r_gap_rest: float = 0.025    # Strictly positive Resting Ring (Wave 19 Thm 1)
    c0_sigma_gap: float = 0.010     # Exact Stage S4 / Wave 19 resting ring noise
    c0_gap_steps: int = 24
    c0_lambda_gap: float = 6.0
    c0_amp_max: float = 4.0
    allow_zero_rest_ablation: bool = False  # Fail-closed default enforces r_rest > 0; True only for controlled ablation
    seed: int = 0
    c0_singleton_reference_drive: Optional[float] = None


class _ColdPageEntry:
    """Internal mutable cold-tier page container."""

    __slots__ = (
        "page_id",
        "n_tokens",
        "keys",
        "values",
        "raw_mean",
        "centroid_cold",
        "gauge_fold_op",
        "gauge_fold_offset",
        "content_frame_pos",
        "folded_state_sha256",
        "nematic_sketch",
        "sm_info_gain",
        "unfolded_refcount",
    )

    def __init__(
        self,
        *,
        page_id: int,
        keys: Float64Array,
        values: Float64Array,
        raw_mean: Float64Array,
        centroid_cold: Float64Array,
        gauge_fold_op: Float64Array,
        gauge_fold_offset: Optional[Float64Array] = None,
        content_frame_pos: int,
        folded_state_sha256: str,
        nematic_sketch: Optional[Float64Array],
        sm_info_gain: float = 0.0,
    ) -> None:
        self.page_id = int(page_id)
        self.n_tokens = int(keys.shape[0])
        self.keys = keys
        self.values = values
        self.raw_mean = raw_mean
        self.centroid_cold = centroid_cold
        self.gauge_fold_op = gauge_fold_op
        self.gauge_fold_offset = gauge_fold_offset
        self.content_frame_pos = int(content_frame_pos)
        self.folded_state_sha256 = str(folded_state_sha256)
        self.nematic_sketch = nematic_sketch
        self.sm_info_gain = float(sm_info_gain)
        self.unfolded_refcount = 0

    def to_descriptor(self) -> ArchivePageDescriptor:
        c_copy = self.centroid_cold.copy()
        c_copy.setflags(write=False)
        g_copy = self.gauge_fold_op.copy()
        g_copy.setflags(write=False)
        z_copy = None
        if self.gauge_fold_offset is not None:
            z_copy = self.gauge_fold_offset.copy()
            z_copy.setflags(write=False)
        return ArchivePageDescriptor(
            page_id=self.page_id,
            n_tokens=self.n_tokens,
            centroid_cold=c_copy,
            gauge_fold_op=g_copy,
            gauge_fold_offset=z_copy,
            content_frame_pos=self.content_frame_pos,
            folded_state_sha256=self.folded_state_sha256,
        )


class FoldCoreArchive:
    """
    Pure-Physics Lossless Two-Tier Virtual Memory & Rigid `O(D)` Portable Vault.
    Conforms strictly to `FoldCoreArchiveProtocol` (`LIVING_MIND_V01_INTEGRATION_CONTRACT.md §3.7`).
    """

    def __init__(self, cfg: Optional[FoldCoreArchiveConfig] = None) -> None:
        self.cfg: FoldCoreArchiveConfig = FoldCoreArchiveConfig() if cfg is None else cfg
        _require(int(self.cfg.dim) >= 2, f"dim must be >= 2, got {self.cfg.dim}")
        _require(
            self.cfg.radar_mode in (
                "coherence_capital",
                "causal_sherman_morrison",
                "coherence_capital_nematic",
                "centered_only",
                "mean_pool",
                "random",
            ),
            f"Unsupported radar_mode: {self.cfg.radar_mode}",
        )
        _require(
            self.cfg.centroid_drive_mode in ("polar_lift", "relu_cos", "nematic_abs"),
            f"Unsupported centroid_drive_mode: {self.cfg.centroid_drive_mode}",
        )
        _require(int(self.cfg.sketch_rank) >= 0 and int(self.cfg.sketch_rank) <= int(self.cfg.dim),
                 f"Invalid sketch_rank={self.cfg.sketch_rank} for dim={self.cfg.dim}")
        _require(float(self.cfg.pullback_ridge) > 0.0, "pullback_ridge must be > 0")
        _require(float(self.cfg.sm_eps0) > 0.0, "sm_eps0 must be > 0")
        ref = self.cfg.c0_singleton_reference_drive
        if ref is not None:
            _require(type(ref) in (int, float) and 0.0 <= ref <= 1.0,
                     "c0_singleton_reference_drive must be a finite drive in [0, 1]")
        if bool(self.cfg.allow_zero_rest_ablation):
            _require(float(self.cfg.c0_r_gap_rest) >= 0.0, "c0_r_gap_rest must be >= 0")
        else:
            _require(float(self.cfg.c0_r_gap_rest) > 0.0, "Wave 19 invariant: c0_r_gap_rest must be strictly > 0!")

        self.dim: int = int(self.cfg.dim)
        self.rng: np.random.Generator = np.random.default_rng(
            np.random.SeedSequence([int(self.cfg.seed), 3305, 0])
        )
        self._organisms: Optional[OrganismBank] = None
        self._pages: dict[int, _ColdPageEntry] = {}
        self._page_id_order: list[int] = []
        self._next_page_id: int = 0
        self._eviction_barrier_depth: int = 0
        self._active_unfolded_ids: set[int] = set()

        # Strictly causal archived-bath Cold-Index geometry (zero query leakage!)
        self._bath_mean: Float64Array = np.zeros(self.dim, dtype=np.float64)
        self._pullback_W: Float64Array = np.eye(self.dim, dtype=np.float64)
        self._cold_centroids_mat: Float64Array = np.zeros((0, self.dim), dtype=np.float64)
        self._cold_index_pr_cached: float = 0.0
        self._index_dirty: bool = False

        # Streaming O(D^2) Causal Burg-Sherman-Morrison precision state (Lean CausalBurgSM!)
        self._sm_P: Float64Array = (1.0 / float(self.cfg.sm_eps0)) * np.eye(self.dim, dtype=np.float64)
        self._sm_S: Float64Array = float(self.cfg.sm_eps0) * np.eye(self.dim, dtype=np.float64)
        self._sm_cum_logdet: float = float(self.dim) * math.log(float(self.cfg.sm_eps0))
        self._sm_sum_raw: Float64Array = np.zeros(self.dim, dtype=np.float64)
        self._sm_count: int = 0
        # Cached O(P*D + D^2) query-time Sherman-Morrison Mahalanobis buffers (rebuilt on C3 refresh)
        self._sm_Mc: Float64Array = np.zeros((0, self.dim), dtype=np.float64)
        self._sm_m_norms: Float64Array = np.zeros(0, dtype=np.float64)

        # Persistent C0 radar oscillator complex state (relaxes smoothly via RestingGap ODE!)
        self._w_radar: Float64Array = np.zeros(0, dtype=np.complex128)

        # Audit telemetry
        self.total_c0_radar_waves: int = 0
        self.single_lit_radar_waves: int = 0
        self.multi_lit_radar_waves: int = 0
        self.zero_lit_radar_waves: int = 0
        self.familiarity_abstentions: int = 0
        self.total_unfold_calls: int = 0
        self.total_refold_calls: int = 0
        self.max_gauge_orth_err: float = 0.0
        self.max_gauge_det_err: float = 0.0
        self.last_import_procrustes_residual: float = 0.0
        self.last_import_anchor_rel_err: float = 0.0
        self.last_import_gram_rel_err: float = 0.0
        self.last_import_anchor_rank: int = 0
        self.last_import_anchor_cond_ratio: float = 0.0
        self.last_radar_raw_energy_peak: float = 0.0
        self.last_radar_free_energy: float = 0.0

    @property
    def n_retained_pages(self) -> int:
        return len(self._page_id_order)

    @property
    def cold_index_pr(self) -> float:
        self._ensure_cold_index_fresh()
        return float(self._cold_index_pr_cached)

    @property
    def total_archived_tokens(self) -> int:
        tot = 0
        for pid in self._page_id_order:
            tot += self._pages[pid].n_tokens
        return tot

    @property
    def eviction_barrier_active(self) -> bool:
        return self._eviction_barrier_depth > 0

    def sherman_morrison_mdl_error(self) -> float:
        """
        Verify exact Matrix Determinant Lemma telescoping identity (`CausalBurgShermanMorrison.lean`):
          `|(D log eps0 + sum_t log(1 + u_t^T P_{t-1} u_t)) - log det(S_T)|`.
        """
        sign, logdet_direct = np.linalg.slogdet(self._sm_S)
        _require(float(sign) > 0.0, "Non-positive determinant in Sherman-Morrison covariance")
        return abs(float(self._sm_cum_logdet) - float(logdet_direct))

    def begin_eviction_barrier(self) -> None:
        self._eviction_barrier_depth += 1

    def end_eviction_barrier(self) -> None:
        _require(self._eviction_barrier_depth > 0, "end_eviction_barrier called without matching begin")
        self._eviction_barrier_depth -= 1
        if self._eviction_barrier_depth == 0:
            self._ensure_cold_index_fresh()

    def _compute_page_nematic_sketch(
        self,
        keys_centered_mapped: Float64Array,
        rank: int,
    ) -> Optional[Float64Array]:
        """
        Compute top-`rank` weighted nematic subspace directions of a page (zero `argmax`/`sort`).
        When `use_polar_lift_sketch=True`, lifts page keys onto `S^D` via `polar_hemisphere_lift`
        before eigendecomposition so antipodal `+/-v` pages become orthogonal (`<lift(+v), lift(-v)> = 0`)
        even under pure quadratic nematic projection `||sk @ lift(q)||^2`!
        """
        r = int(rank)
        if r <= 0:
            return None
        B = int(keys_centered_mapped.shape[0])
        K_u = _row_unit_normalize(keys_centered_mapped)
        if bool(self.cfg.use_polar_lift_sketch):
            K_u = polar_hemisphere_lift(K_u)
        d_sk = int(K_u.shape[1])
        S = (K_u.T @ K_u) / float(B if B > 0 else 1)
        eigvals, eigvecs = np.linalg.eigh(S)
        eff_r = r if r <= d_sk else d_sk
        top_vecs = eigvecs[:, d_sk - eff_r : d_sk].T
        top_vals = np.maximum(eigvals[d_sk - eff_r : d_sk], 0.0)
        weighted = top_vecs * np.sqrt(top_vals)[:, None]
        return np.ascontiguousarray(weighted, dtype=np.float64)

    def _reset_sherman_morrison_state(self) -> None:
        eps0 = float(self.cfg.sm_eps0)
        self._sm_P = (1.0 / eps0) * np.eye(self.dim, dtype=np.float64)
        self._sm_S = eps0 * np.eye(self.dim, dtype=np.float64)
        self._sm_cum_logdet = float(self.dim) * math.log(eps0)
        self._sm_sum_raw = np.zeros(self.dim, dtype=np.float64)
        self._sm_count = 0

    def _update_sherman_morrison_online(self, raw_mean: Float64Array) -> tuple[Float64Array, float]:
        """
        `CausalSM v2` — Strictly causal O(D^2) online Burg-Sherman-Morrison rank-1 precision
        update (`CausalBurgShermanMorrison.lean`) with IMMUTABLE unit-sphere cold centroids:
          - ZERO `eigh` / `svd` ever;
          - Exact `0.0` drift on every previously archived page centroid (each page stores its
            immutable unit-normalized mean `m_u in S^{D-1}`);
          - Exact Matrix Determinant Lemma information gain `log(1 + u^T P_{t-1} u)`;
          - At query time (`_compute_radar_drives`), ALL pages are compared in the shared live
            metric `P_t`, completely eliminating `P = 256` arrival-order scale drift while
            preserving exact `O(D)` equivariance!
        """
        m_u = _unit_vec(np.asarray(raw_mean, dtype=np.float64).ravel())
        # Strictly causal residual against prior bath mean (avoids self-cancellation on page 0)
        if self._sm_count >= 1:
            mu_prev = self._sm_sum_raw / float(self._sm_count)
            u = m_u - mu_prev
        else:
            u = m_u.copy()

        # Exact rank-1 Sherman-Morrison precision update: P_t = P_{t-1} - (Pu)(Pu)^T / (1 + u^T P_{t-1} u)
        Pu = self._sm_P @ u
        denom = 1.0 + float(np.dot(u, Pu))
        info_gain = math.log(denom) if denom > 1e-18 else 0.0
        self._sm_P = self._sm_P - np.outer(Pu, Pu) / (denom if denom > 1e-18 else 1.0)
        # Maintain exact symmetry against FP64 rounding
        self._sm_P = 0.5 * (self._sm_P + self._sm_P.T)
        self._sm_S = self._sm_S + np.outer(u, u)
        self._sm_cum_logdet += info_gain

        self._sm_sum_raw = self._sm_sum_raw + m_u
        self._sm_count += 1
        self._bath_mean = self._sm_sum_raw / float(self._sm_count)

        # Immutable unit-sphere centroid for this page (exact 0.0 anchor drift forever!)
        return m_u.copy(), info_gain

    def _rebuild_cold_index(self) -> None:
        """
        Clock `C3` Cold-Index Coherence Capital consolidation strictly over already-archived
        page summaries (ZERO query access, exact `O(D)` equivariance).
        """
        P = len(self._page_id_order)
        if P == 0:
            self._bath_mean = np.zeros(self.dim, dtype=np.float64)
            self._pullback_W = np.eye(self.dim, dtype=np.float64)
            self._cold_centroids_mat = np.zeros((0, self.dim), dtype=np.float64)
            self._cold_index_pr_cached = 0.0
            self._index_dirty = False
            return

        mode = self.cfg.radar_mode
        if mode == "causal_sherman_morrison":
            # Storage-immutable mode: assemble matrix directly from immutable unit centroids!
            C = np.empty((P, self.dim), dtype=np.float64)
            for idx, pid in enumerate(self._page_id_order):
                C[idx] = self._pages[pid].centroid_cold
            self._cold_centroids_mat = np.ascontiguousarray(C, dtype=np.float64)
            if P == 1:
                self._sm_Mc = np.zeros((1, self.dim), dtype=np.float64)
                self._sm_m_norms = np.ones(1, dtype=np.float64)
                self._cold_index_pr_cached = 1.0
            else:
                # Cache Mc & Mahalanobis norms here so queries cost O(P*D + D^2) (never O(P*D^2)!)
                Mc = np.ascontiguousarray(C - self._bath_mean[None, :], dtype=np.float64)
                PM = Mc @ self._sm_P
                m_norms = np.sqrt(np.maximum(np.sum(Mc * PM, axis=1), 1e-18))
                self._sm_Mc = Mc
                self._sm_m_norms = np.ascontiguousarray(m_norms, dtype=np.float64)
                G_m = (Mc @ PM.T) / (m_norms[:, None] * m_norms[None, :])
                tr = float(np.trace(G_m))
                frob_sq = float(np.sum(G_m * G_m))
                self._cold_index_pr_cached = float((tr * tr) / frob_sq) if frob_sq > 1e-18 else 0.0
            self._index_dirty = False
            return

        raw_means = np.empty((P, self.dim), dtype=np.float64)
        for idx, pid in enumerate(self._page_id_order):
            raw_means[idx] = self._pages[pid].raw_mean

        if mode == "mean_pool" or mode == "random" or P == 1:
            self._bath_mean = np.zeros(self.dim, dtype=np.float64)
            self._pullback_W = np.eye(self.dim, dtype=np.float64)
            C = _row_unit_normalize(raw_means)
        elif mode == "centered_only":
            # Parameter-free, scale-invariant, O(D)-equivariant Rank-1 Partial Cone Shrinkage
            # (Closes R3 Note D radial-scale mismatch!):
            #   unit_means = normalize(raw_means), mu_S = mean(unit_means),
            #   T(v) = (I - mu_S mu_S^T) v = v - (v . mu_S) mu_S.
            # Note: since ||mu_S|| < 1 unless all pages collapse onto one ray, T is a symmetric
            # positive-definite partial shrinkage along mu_hat (attenuating by 1 - ||mu_S||^2, NOT
            # hard-zeroing mu_hat), reducing smoothly to exact MeanPool when mu_S -> 0 at 1.016x-1.004x bytes!
            unit_means = _row_unit_normalize(raw_means)
            mu_s = np.mean(unit_means, axis=0)
            self._bath_mean = np.ascontiguousarray(mu_s, dtype=np.float64)
            self._pullback_W = np.eye(self.dim, dtype=np.float64)
            proj_s = unit_means @ mu_s
            C = _row_unit_normalize(unit_means - np.outer(proj_s, mu_s))
        else:
            # `coherence_capital` or `coherence_capital_nematic`:
            self._bath_mean = np.mean(raw_means, axis=0)
            centered = raw_means - self._bath_mean[None, :]
            cov = (centered.T @ centered) / float(P)
            eigvals, eigvecs = np.linalg.eigh(cov)
            inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + float(self.cfg.pullback_ridge))
            W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
            self._pullback_W = np.ascontiguousarray(W, dtype=np.float64)
            C0 = _row_unit_normalize(centered @ self._pullback_W.T)
            C = C0.copy()

            # Anchored Cold-Index Coherence Capital spherical ascent (Modules 23 Thm 3 & 25 Thm 1)
            n_cc = int(self.cfg.cc_repulsion_steps)
            lam_cc = float(self.cfg.cc_repulsion_lambda)
            eta_cc = float(self.cfg.cc_repulsion_eta)
            if n_cc > 0 and lam_cc > 0.0 and P >= 2:
                for _ in range(n_cc):
                    S_c = C.T @ C
                    frob_sq = float(np.sum(S_c * S_c))
                    if frob_sq <= 1e-18:
                        break
                    grad_rep = (-4.0 * float(P) / frob_sq) * (C @ S_c)
                    grad_amb = C0 + lam_cc * grad_rep
                    rad = np.sum(grad_amb * C, axis=1, keepdims=True)
                    grad_tan = grad_amb - rad * C
                    gn = np.linalg.norm(grad_tan, axis=1, keepdims=True)
                    scale = np.minimum(1.0, 0.5 / np.maximum(gn, 1e-12))
                    C = _row_unit_normalize(C + (eta_cc * scale) * grad_tan)

        sk_rank = int(self.cfg.sketch_rank) if mode == "coherence_capital_nematic" else 0
        for idx, pid in enumerate(self._page_id_order):
            entry = self._pages[pid]
            entry.centroid_cold = C[idx].copy()
            if sk_rank > 0:
                k_mapped = (entry.keys - self._bath_mean[None, :]) @ self._pullback_W.T
                entry.nematic_sketch = self._compute_page_nematic_sketch(k_mapped, sk_rank)
            else:
                entry.nematic_sketch = None

        self._cold_centroids_mat = np.ascontiguousarray(C, dtype=np.float64)
        self._cold_index_pr_cached = _gram_participation_ratio(self._cold_centroids_mat)
        self._index_dirty = False

    def _ensure_cold_index_fresh(self) -> None:
        if self._index_dirty:
            self._rebuild_cold_index()

    def fold_episode_page(
        self,
        keys: Float64Array,
        values: Float64Array,
        *,
        gauge_fold_op: Optional[Float64Array] = None,
        gauge_fold_offset: Optional[Float64Array] = None,
        content_frame_pos: int = 0,
    ) -> ArchivePageDescriptor:
        """Compress an episode block into Cold tier while maintaining wide Cold-Index C_p geometry."""
        K = np.ascontiguousarray(np.asarray(keys, dtype=np.float64))
        V = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        _require(K.ndim == 2 and V.ndim == 2 and K.shape == V.shape, f"keys/values shape mismatch: {K.shape} vs {V.shape}")
        _require(int(K.shape[0]) >= 1 and int(K.shape[1]) == self.dim, f"Expected (B>=1, {self.dim}), got {K.shape}")
        _require(bool(np.all(np.isfinite(K))) and bool(np.all(np.isfinite(V))), "keys/values contain non-finite entries")

        offset = None
        if gauge_fold_offset is not None:
            _require(gauge_fold_op is not None, "affine pages require an explicit gauge_fold_op")
            _require(np.asarray(gauge_fold_op).dtype.kind in "fiu", "expected a real gauge_fold_op")
            z = np.asarray(gauge_fold_offset)
            _require(z.shape == (self.dim,) and z.dtype.kind in "fiu", "invalid gauge_fold_offset")
            offset = np.array(z, dtype=np.float64, copy=True)
            _require(bool(np.isfinite(offset).all()), "non-finite gauge_fold_offset")
        if gauge_fold_op is None:
            R_op = np.eye(self.dim, dtype=np.float64)
            orth_err, det_err = 0.0, 0.0
        else:
            R_op = np.array(gauge_fold_op, dtype=np.float64, order="C", copy=True)
            _require(R_op.shape == (self.dim, self.dim), f"gauge_fold_op shape {R_op.shape} != ({self.dim}, {self.dim})")
            orth_err, det_err = verify_orthogonal_matrix(R_op, require_special=True, tol=1e-10)
        if orth_err > self.max_gauge_orth_err:
            self.max_gauge_orth_err = orth_err
        if det_err > self.max_gauge_det_err:
            self.max_gauge_det_err = det_err

        pos_int = int(content_frame_pos)
        if int(self.cfg.time_cell_dim) > 0 and pos_int != 0:
            R_inv = make_rope_block_rotation(
                self.dim,
                -pos_int,
                time_cell_dim=int(self.cfg.time_cell_dim),
                base=float(self.cfg.rope_base),
            )
            K_store = np.ascontiguousarray(K @ R_inv.T, dtype=np.float64)
        else:
            K_store = K.copy()
        V_store = V.copy()

        raw_mean = np.mean(K_store, axis=0)
        sha = _page_content_sha256(K_store, V_store, R_op, pos_int, offset)

        if self.cfg.radar_mode == "causal_sherman_morrison":
            init_centroid, info_gain = self._update_sherman_morrison_online(raw_mean)
        else:
            init_centroid = _unit_vec(raw_mean)
            info_gain = 0.0

        pid = self._next_page_id
        self._next_page_id += 1
        entry = _ColdPageEntry(
            page_id=pid,
            keys=K_store,
            values=V_store,
            raw_mean=raw_mean,
            centroid_cold=init_centroid,
            gauge_fold_op=R_op,
            gauge_fold_offset=offset,
            content_frame_pos=pos_int,
            folded_state_sha256=sha,
            nematic_sketch=None,
            sm_info_gain=info_gain,
        )
        self._pages[pid] = entry
        self._page_id_order.append(pid)
        self._index_dirty = True

        # Grow persistent C0 radar oscillator ring cleanly on the Resting Ring
        if self._w_radar.shape[0] < len(self._page_id_order):
            ang_new = float(self.rng.uniform(0.0, 2.0 * math.pi))
            r_init = float(self.cfg.c0_r_gap_rest) if float(self.cfg.c0_r_gap_rest) > 0.0 else 0.01
            w_new = np.array([r_init * complex(math.cos(ang_new), math.sin(ang_new))], dtype=np.complex128)
            self._w_radar = np.concatenate([self._w_radar, w_new])

        if self._eviction_barrier_depth == 0:
            self._rebuild_cold_index()
        return entry.to_descriptor()

    def _map_query_with_unnormalized_energy(self, query_cue: Float64Array) -> tuple[Float64Array, float]:
        """
        Tip #4 (Unnormalized Confidence Separation):
        Returns `(q_mapped_unit, raw_query_signal_norm)` WITHOUT discarding query magnitude
        before uncertainty / familiarity gating!
        """
        q = np.asarray(query_cue, dtype=np.float64).ravel()
        _require(int(q.shape[0]) == self.dim, f"query_cue dim mismatch: {q.shape[0]} vs {self.dim}")
        raw_norm = float(np.linalg.norm(q))
        if raw_norm <= float(self.cfg.min_query_norm_gate):
            return np.zeros(self.dim, dtype=np.float64), raw_norm

        q_u = q / raw_norm
        mode = self.cfg.radar_mode
        if mode in ("mean_pool", "random") or len(self._page_id_order) <= 1:
            return q_u, raw_norm
        if mode == "centered_only":
            # Exact scale-invariant Rank-1 Schur Cone Suppressor matching _rebuild_cold_index:
            #   T(q_u) = q_u - (q_u . mu_S) mu_S
            q_c = q_u - float(np.dot(q_u, self._bath_mean)) * self._bath_mean
            c_norm = float(np.linalg.norm(q_c))
            return (q_c / c_norm if c_norm > 1e-12 else np.zeros(self.dim, dtype=np.float64)), min(raw_norm, c_norm)
        if mode == "causal_sherman_morrison":
            # Returns raw centered query (unnormalized) alongside signal strength; exact live
            # Mahalanobis cosine in the shared P_t metric is computed in `_compute_radar_drives`.
            q_c = q_u - self._bath_mean
            c_norm = float(np.linalg.norm(q_c))
            if c_norm <= 1e-12:
                return np.zeros(self.dim, dtype=np.float64), 0.0
            return q_c, min(raw_norm, c_norm)

        q_c = q_u - self._bath_mean
        c_norm = float(np.linalg.norm(q_c))
        if c_norm <= 1e-12:
            return np.zeros(self.dim, dtype=np.float64), 0.0
        q_w = self._pullback_W @ q_c
        return _unit_vec(q_w), min(raw_norm, c_norm)

    def _compute_radar_drives(self, query_cue: Float64Array) -> tuple[Float64Array, Float64Array, float]:
        """
        Compute BOTH:
          - `h_drive` in `[0, 1]` using isometric Polar-Hemisphere Lift `(1 + cos)/2`
            (eliminating `+/-p` antipodal collisions in `C0` oscillator competition!), AND
          - `raw_overlaps` (unnormalized confidence energies for abstention & Boltzmann free energy!).
        """
        self._ensure_cold_index_fresh()
        P = len(self._page_id_order)
        if P == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, 0.0

        q_rad, sig_norm = self._map_query_with_unnormalized_energy(query_cue)
        if sig_norm <= float(self.cfg.min_query_norm_gate):
            z = np.zeros(P, dtype=np.float64)
            return z, z, 0.0

        if self.cfg.radar_mode == "causal_sherman_morrison" and P >= 2:
            # CausalSM v2: O(P*D + D^2) Mahalanobis cosine in the shared live precision metric P_t
            # using cached `(Mc, m_norms)` from `_rebuild_cold_index` (exact O(D) equivariance!).
            # Note: `raw_overlaps` pairs Euclidean signal strength `sig_norm` with the Mahalanobis
            # cosine so OOD low-norm cues remain gated by unnormalized Euclidean energy.
            Pq = self._sm_P @ q_rad
            q_m_norm = math.sqrt(max(float(np.dot(q_rad, Pq)), 1e-18))
            cos_vals = np.clip((self._sm_Mc @ Pq) / (self._sm_m_norms * q_m_norm), -1.0, 1.0)
        else:
            cos_vals = self._cold_centroids_mat @ q_rad
        # Unnormalized raw overlap scaled by query signal strength (never hides noise collapse!)
        raw_overlaps = sig_norm * cos_vals

        c_mode = str(self.cfg.centroid_drive_mode)
        if (not bool(self.cfg.use_polar_lift_drive)) and c_mode == "polar_lift":
            c_mode = "relu_cos"

        if c_mode == "polar_lift":
            # Exact polar-hemisphere inner product: <lift(c_p), lift(q_rad)> == (1 + <c_p, q_rad>) / 2 in [0, 1]
            if self.cfg.radar_mode == "causal_sherman_morrison" and P >= 2:
                h_cent = np.clip(0.5 * (1.0 + cos_vals), 0.0, 1.0)
            else:
                c_lifted = polar_hemisphere_lift(self._cold_centroids_mat)
                q_lifted = polar_hemisphere_lift(q_rad)
                h_cent = np.clip(c_lifted @ q_lifted, 0.0, 1.0)
        elif c_mode == "nematic_abs":
            # Even-power projective RP^{D-1} nematic overlap |<c_p, q_rad>| (sign-blind +/-c collision!)
            h_cent = np.abs(cos_vals)
        else:
            h_cent = np.maximum(0.0, cos_vals)

        if self.cfg.radar_mode == "coherence_capital_nematic" and int(self.cfg.sketch_rank) > 0:
            q_sk = polar_hemisphere_lift(q_rad) if bool(self.cfg.use_polar_lift_sketch) else q_rad
            h_nem = np.empty(P, dtype=np.float64)
            for idx, pid in enumerate(self._page_id_order):
                sk = self._pages[pid].nematic_sketch
                if sk is None:
                    h_nem[idx] = 0.0
                else:
                    proj = sk @ q_sk
                    h_nem[idx] = float(np.dot(proj, proj))
            h_nem_amp = np.sqrt(np.maximum(0.0, h_nem))
            w_n = float(self.cfg.nematic_blend)
            h_drive = (1.0 - w_n) * h_cent + w_n * h_nem_amp
            raw_energy = (1.0 - w_n) * raw_overlaps + w_n * (sig_norm * h_nem_amp)
            return h_drive, raw_energy, sig_norm

        return h_cent, raw_overlaps, sig_norm

    def _run_resting_gap_ode_radar(self, P: int, rng_use: np.random.Generator) -> tuple[Float64Array, Float64Array]:
        """
        Wave 19 Thm 1 decoupled Resting Ring ODE (`r_rest = 0.025 > 0`, `sigma_gap = 0.010`):
        Erases prior winner amplitude exponentially onto the strictly positive resting ring,
        breaking `r = 0` scale-invariance and eliminating Rayleigh-tail lottery upsets!
        """
        cfg = self.cfg
        if self._w_radar.shape[0] != P:
            phases = rng_use.uniform(0.0, 2.0 * math.pi, size=P)
            r_init = float(cfg.c0_r_gap_rest) if float(cfg.c0_r_gap_rest) > 0.0 else 0.01
            self._w_radar = r_init * (np.cos(phases) + 1j * np.sin(phases))

        wr = self._w_radar.real.copy()
        wi = self._w_radar.imag.copy()
        dt = float(cfg.c0_dt)
        g_steps = int(cfg.c0_gap_steps)
        lam_gap = float(cfg.c0_lambda_gap)
        r_rest = float(cfg.c0_r_gap_rest)
        amp_max = float(cfg.c0_amp_max)
        amp_max_sq = amp_max * amp_max
        decay = math.exp(-lam_gap * dt)
        r_shift = r_rest * (1.0 - decay)
        gap_noise = float(cfg.c0_sigma_gap) * math.sqrt(dt / 2.0)

        if g_steps > 0:
            if gap_noise > 0.0:
                gn_re = rng_use.standard_normal((g_steps, P)) * gap_noise
                gn_im = rng_use.standard_normal((g_steps, P)) * gap_noise
            else:
                gn_re = None
                gn_im = None
            for gs in range(g_steps):
                mag = np.sqrt(wr * wr + wi * wi)
                sc = decay + r_shift / np.maximum(mag, 1e-12)
                sc = np.where(mag > 1e-12, sc, 0.0)
                wr = wr * sc
                wi = wi * sc
                if gn_re is not None and gn_im is not None:
                    wr = wr + gn_re[gs]
                    wi = wi + gn_im[gs]
                p_now = wr * wr + wi * wi
                over = p_now > amp_max_sq
                if bool(over.any()):
                    s_cap = amp_max / np.sqrt(np.maximum(p_now[over], 1e-30))
                    wr[over] *= s_cap
                    wi[over] *= s_cap

        self._w_radar = wr + 1j * wi
        return wr, wi

    def _run_c0_radar_wave(
        self,
        h: Float64Array,
        active_mask: np.ndarray,
        rng_use: np.random.Generator,
    ) -> tuple[Float64Array, np.ndarray]:
        """
        Single physical `C0` Stuart-Landau + lit-only lateral-inhibition radar wave
        starting from the Wave 19 Resting Ring (LITERAL ZERO `argmax`/`sort`!).
        """
        cfg = self.cfg
        real_count = int(h.shape[0])
        ref = cfg.c0_singleton_reference_drive
        if ref is not None and int(np.count_nonzero(active_mask)) == 1:
            # The additional oscillator competes in the same ODE but has no
            # page ID. Keep familiarity, admission and telemetry on real pages.
            h = np.append(h, ref)
            active_mask = np.append(active_mask, True)
            if len(self._w_radar) == real_count:
                phase = rng_use.uniform(0.0, 2.0 * math.pi)
                w_ref = cfg.c0_r_gap_rest * np.exp(1j * phase)
                self._w_radar = np.append(self._w_radar, w_ref)
        P = int(h.shape[0])
        dt = float(cfg.c0_dt)
        theta_lit = float(cfg.c0_theta_lit)
        gamma_inh = float(cfg.c0_gamma_inh)
        amp_max = float(cfg.c0_amp_max)
        amp_max_sq = amp_max * amp_max

        wr, wi = self._run_resting_gap_ode_radar(P, rng_use)

        # Pure d435_body.py ZERO-STD, ZERO-ARGMAX physical C0 drive (mean-field inhibition only!)
        h_phi = np.power(np.maximum(0.0, h), float(cfg.c0_drive_power))
        active_vals = h_phi[active_mask]
        mean_h = float(np.mean(active_vals)) if active_vals.size > 0 else 0.0
        mu_act = float(cfg.c0_mu_recall) - float(cfg.c0_g_recall) * mean_h
        mu_vec = np.where(active_mask, mu_act, -12.0)
        dt_base = dt * (mu_vec + float(cfg.c0_g_recall) * np.where(active_mask, h_phi, 0.0))

        steps = int(cfg.c0_steps)
        noise_scale = float(cfg.c0_sigma_noise) * math.sqrt(dt / 2.0)
        if noise_scale > 0.0:
            n_re = rng_use.standard_normal((steps, P)) * noise_scale
            n_im = rng_use.standard_normal((steps, P)) * noise_scale
        else:
            n_re = None
            n_im = None

        neg_dt = -dt
        neg_dt_gamma = -dt * gamma_inh
        for st in range(steps):
            p_now = wr * wr + wi * wi
            lit_now = p_now > theta_lit
            arg = dt_base + neg_dt * p_now
            if bool(lit_now.any()):
                lit_p = np.where(lit_now, p_now, 0.0)
                arg = arg + neg_dt_gamma * (float(lit_p.sum()) - lit_p)
            arg = np.clip(arg, -20.0, 2.0)
            fac = np.exp(arg)
            wr = wr * fac
            wi = wi * fac
            if n_re is not None and n_im is not None:
                wr = wr + n_re[st]
                wi = wi + n_im[st]
            p_now = wr * wr + wi * wi
            over = p_now > amp_max_sq
            if bool(over.any()):
                s_cap = amp_max / np.sqrt(np.maximum(p_now[over], 1e-30))
                wr[over] *= s_cap
                wi[over] *= s_cap

        wr, wi = wr[:real_count], wi[:real_count]
        active_mask = active_mask[:real_count]
        self._w_radar = wr + 1j * wi
        p_final = wr * wr + wi * wi
        lit_final = (p_final > theta_lit) & active_mask
        n_lit = int(np.sum(lit_final))
        self.total_c0_radar_waves += 1
        if n_lit == 1:
            self.single_lit_radar_waves += 1
        elif n_lit > 1:
            self.multi_lit_radar_waves += 1
        else:
            self.zero_lit_radar_waves += 1
        return p_final, lit_final

    def radar_select_pages(
        self,
        query_cue: Float64Array,
        *,
        top_k: int = 4,
        rng_use: Optional[np.random.Generator] = None,
    ) -> list[ArchivePageDescriptor]:
        """
        Zero-`argmax` physical `C0` Stuart-Landau radar selection over Cold-Index Coherence
        Capital centroids using refractory inhibition-of-return waves + unnormalized energy gating.
        """
        self._ensure_cold_index_fresh()
        P = len(self._page_id_order)
        k_req = int(top_k)
        _require(k_req >= 1, f"top_k must be >= 1, got {k_req}")
        if P == 0:
            return []
        rng = self.rng if rng_use is None else rng_use
        k_eff = k_req if k_req <= P else P

        if self.cfg.radar_mode == "random":
            chosen_idx = rng.choice(P, size=k_eff, replace=False)
            return [self._pages[self._page_id_order[int(i)]].to_descriptor() for i in chosen_idx.tolist()]

        h_drive, raw_energy, sig_norm = self._compute_radar_drives(query_cue)
        if sig_norm <= float(self.cfg.min_query_norm_gate):
            self.last_radar_raw_energy_peak = 0.0
            self.last_radar_free_energy = 0.0
            self.familiarity_abstentions += 1
            return []

        # Record unnormalized peak overlap & Boltzmann free energy (scalar max/logsumexp, ZERO argmax!)
        e_peak = float(np.max(raw_energy))
        beta_fe = 8.0
        fe = float(e_peak + math.log(float(np.mean(np.exp(beta_fe * (raw_energy - e_peak))))) / beta_fe)
        self.last_radar_raw_energy_peak = e_peak
        self.last_radar_free_energy = fe

        if float(self.cfg.familiarity_energy_floor) > 0.0 and e_peak < float(self.cfg.familiarity_energy_floor):
            self.familiarity_abstentions += 1
            return []

        active_mask = np.ones(P, dtype=bool)
        selected_indices: list[int] = []

        for _ in range(k_eff):
            if not bool(active_mask.any()):
                break
            _, lit = self._run_c0_radar_wave(h_drive, active_mask, rng)
            lit_ids = np.nonzero(lit)[0]
            if lit_ids.size == 0:
                break
            for idx_np in lit_ids.tolist():
                idx_i = int(idx_np)
                if len(selected_indices) < k_eff and active_mask[idx_i]:
                    selected_indices.append(idx_i)
                    active_mask[idx_i] = False
            if len(selected_indices) >= k_eff:
                break

        return [self._pages[self._page_id_order[i]].to_descriptor() for i in selected_indices]

    def unfold_pages_exact(
        self,
        page_ids: Sequence[int],
        *,
        target_frame_pos: Optional[int] = None,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Reversibly restore exact Hot-tier `(keys, values)` with SHA-256 verification and
        optional content-frame position re-basing (`Gate 17D` / `Module 20` / `Module 22`).
        """
        _require(len(page_ids) >= 1, "unfold_pages_exact requires at least one page_id")
        resolved_pids: list[int] = []
        key_chunks: list[Float64Array] = []
        val_chunks: list[Float64Array] = []
        # Validate ALL requested page_ids and SHA-256 digests atomically BEFORE mutating refcounts!
        for raw_pid in page_ids:
            pid = int(raw_pid)
            _require(pid in self._pages, f"Unknown page_id: {pid}")
            entry = self._pages[pid]
            sha_now = _page_content_sha256(
                entry.keys,
                entry.values,
                entry.gauge_fold_op,
                entry.content_frame_pos,
                entry.gauge_fold_offset,
            )
            _require(sha_now == entry.folded_state_sha256, f"Cold page {pid} SHA-256 integrity failure!")

            if int(self.cfg.time_cell_dim) > 0:
                pos_out = entry.content_frame_pos if target_frame_pos is None else int(target_frame_pos)
                if pos_out != 0:
                    R_re = make_rope_block_rotation(
                        self.dim,
                        pos_out,
                        time_cell_dim=int(self.cfg.time_cell_dim),
                        base=float(self.cfg.rope_base),
                    )
                    k_out = np.ascontiguousarray(entry.keys @ R_re.T, dtype=np.float64)
                else:
                    k_out = entry.keys.copy()
            else:
                k_out = entry.keys.copy()
            resolved_pids.append(pid)
            key_chunks.append(k_out)
            val_chunks.append(entry.values.copy())

        for pid in resolved_pids:
            self._pages[pid].unfolded_refcount += 1
            self._active_unfolded_ids.add(pid)

        self.total_unfold_calls += 1
        return (
            np.ascontiguousarray(np.vstack(key_chunks), dtype=np.float64),
            np.ascontiguousarray(np.vstack(val_chunks), dtype=np.float64),
        )

    def refold_pages(self, page_ids: Sequence[int]) -> None:
        """
        Release unfolded pages cleanly back to Cold-only residency.
        Fail-closed Tip #6: forbids evicting/refolding active pages while an eviction barrier
        is held around live settling ticks (`t_stop`).
        Fail-closed refcount check (closes R3 P2-18): validates ALL page_ids exist AND have
        sufficient active `unfolded_refcount` atomically BEFORE decrementing any refcount!
        """
        _require(
            self._eviction_barrier_depth == 0,
            "Cannot refold/evict active pages while eviction barrier is active around settling ticks!",
        )
        # Validate ALL page_ids AND active refcounts atomically before mutating refcounts!
        resolved_pids: list[int] = []
        req_counts: dict[int, int] = {}
        for raw_pid in page_ids:
            pid = int(raw_pid)
            _require(pid in self._pages, f"Unknown page_id in refold_pages: {pid}")
            req_counts[pid] = req_counts.get(pid, 0) + 1
            resolved_pids.append(pid)
        for pid, need in req_counts.items():
            have = int(self._pages[pid].unfolded_refcount)
            _require(
                have >= need,
                f"Refold underflow for page_id={pid}: requested {need} release(s) but unfolded_refcount={have}",
            )
        for pid in resolved_pids:
            entry = self._pages[pid]
            entry.unfolded_refcount -= 1
            if entry.unfolded_refcount == 0 and pid in self._active_unfolded_ids:
                self._active_unfolded_ids.remove(pid)
        self.total_refold_calls += 1

    def compose_page_gauge_ops(self, page_ids: Sequence[int]) -> Float64Array:
        """Associatively compose the `SO(D)` gauge fold operators across a sequence of cold pages."""
        ops = []
        for raw_pid in page_ids:
            pid = int(raw_pid)
            _require(pid in self._pages, f"Unknown page_id: {pid}")
            ops.append(self._pages[pid].gauge_fold_op)
        return compose_so_d_chain(ops, self.dim)

    def _page_packet(self, pid: int) -> AffineGaugePacket:
        _require(type(pid) is int and pid in self._pages, f"Unknown page_id: {pid}")
        e = self._pages[pid]
        _require(e.gauge_fold_offset is not None, f"Missing affine offset for page {pid}")
        sha = _page_content_sha256(e.keys, e.values, e.gauge_fold_op, e.content_frame_pos, e.gauge_fold_offset)
        _require(sha == e.folded_state_sha256, f"Cold page {pid} SHA-256 integrity failure!")
        return AffineGaugePacket(e.gauge_fold_op, e.gauge_fold_offset)

    def compose_page_packets(self, page_ids: Sequence[int]) -> AffineGaugePacket:
        """Raw product in supplied order. No claim about coverage or chart continuity."""
        _require(len(page_ids) > 0, "missing pages")
        return fold_packets((self._page_packet(pid) for pid in page_ids), self.dim)

    def certify_path(self, manifest: PathManifest) -> AffineGaugePacket:
        """Rebuild from current pages, checking the independent writer record without mutating state."""
        _require(isinstance(manifest, PathManifest), "missing path manifest")
        for span in manifest.spans:
            e = self._pages.get(span.page_id)
            _require(e is not None and e.page_id == span.page_id, "missing page")
            _require(e.n_tokens >= span.accepted_steps, "clipped page")
            _require(e.folded_state_sha256 == span.payload_sha256, "stale page digest")
        return self.compose_page_packets(manifest.ordered_ids)

    def get_page_descriptor(self, page_id: int) -> ArchivePageDescriptor:
        self._ensure_cold_index_fresh()
        pid = int(page_id)
        _require(pid in self._pages, f"Unknown page_id: {pid}")
        return self._pages[pid].to_descriptor()

    @property
    def organism_ids(self) -> tuple[str, ...]:
        """Visit keys in insertion order. KV pages retain their own IDs and counters."""
        return () if self._organisms is None else tuple(self._organisms.records)

    def _check_organism_write(self) -> None:
        _require(not self.eviction_barrier_active and not self._active_unfolded_ids,
                 "cannot modify organism bank during an eviction barrier or unfold")
        _require(self.cfg.time_cell_dim == 0, "organism clocks must use physical_time")

    def write_organism(self, visit_id: str, snapshot: OrganismSnapshot, *,
                       encoding: OrganismEncoding = OrganismEncoding()) -> None:
        """Append a site-labelled snapshot. Serialize and validate before publication."""
        self._check_organism_write()
        _require(len(snapshot.packet.z) == self.dim, "incompatible organism dimension")
        incoming = OrganismBank.single(visit_id, snapshot, encoding)
        self._organisms = incoming if self._organisms is None else self._organisms.merge(incoming)

    def wake_organism(self, visit_id: str) -> OrganismSnapshot:
        """Decode one visit in the local chart without advancing any clock or radar."""
        _require(self._organisms is not None, "no organism visits")
        return self._organisms.wake(visit_id)

    def merge_organism_vault(self, vault_bytes: bytes, local_anchor_states: Float64Array, *,
                             reference_frame: Optional[str] = None) -> None:
        """Append a foreign organism-only vault, preserving local pages and live telemetry."""
        self._check_organism_write()
        other = FoldCoreArchive(self.cfg)
        other.import_portable_vault(vault_bytes, local_anchor_states, reference_frame=reference_frame)
        _require(other._organisms is not None and not other._pages,
                 "merge requires an organism-only source vault")
        incoming = other._organisms
        self._organisms = incoming if self._organisms is None else self._organisms.merge(incoming)

    def export_portable_vault(self, anchor_states: Float64Array) -> tuple[PortableVaultHeader, bytes]:
        """Serialize `O(D)`-portable memory vault (zero `pickle`, raw `<f8` + `SHA-256`)."""
        bank = None if self._organisms is None else self._organisms.pack(anchor_states)
        self._ensure_cold_index_fresh()
        records: list[dict[str, Any]] = []
        for pid in self._page_id_order:
            e = self._pages[pid]
            records.append(
                {
                    "page_id": e.page_id,
                    "content_frame_pos": e.content_frame_pos,
                    "folded_state_sha256": e.folded_state_sha256,
                    "keys": e.keys,
                    "values": e.values,
                    "centroid_cold": e.centroid_cold,
                    "raw_mean": e.raw_mean,
                    "gauge_fold_op": e.gauge_fold_op,
                    "gauge_fold_offset": e.gauge_fold_offset,
                    "nematic_sketch": e.nematic_sketch,
                }
            )
        archive_meta = {
            "radar_mode": self.cfg.radar_mode,
            "sketch_rank": int(self.cfg.sketch_rank),
            "time_cell_dim": int(self.cfg.time_cell_dim),
            "cold_index_pr": float(self._cold_index_pr_cached),
        }
        return encode_portable_vault_bytes(
            ambient_dim=self.dim,
            anchor_states=anchor_states,
            page_records=records,
            archive_meta=archive_meta,
            organism_payload=bank,
        )

    def import_portable_vault(
        self,
        vault_bytes: bytes,
        local_anchor_states: Float64Array,
        *,
        proper_rotation_only: bool = False,
        allow_rank_deficient: bool = False,
        min_anchor_cond_ratio: float = 1e-3,
        max_anchor_rel_err: Optional[float] = 0.35,
        max_gram_rel_err: Optional[float] = 0.35,
        allow_replace_active: bool = False,
        reference_frame: Optional[str] = None,
    ) -> PortableVaultHeader:
        """
        Atomically **replaces** all existing cold pages in this archive with a foreign
        `platonic-vault-v1` archive aligned into this body's coordinate frame via closed-form
        rigid Orthogonal Procrustes `Q in O(D)` (`||Q^T Q - I||_F < 1e-13`):
          - Vectors: `K_B = K_A Q^T`, `V_B = V_A Q^T`
          - Optional affine offsets: z_B = Q z_A
          - Gauge operators (adjoint conjugation): `R_B = Q R_A Q^T in SO(D)`
          - Rebuilds Cold-Index Coherence Capital / Sherman-Morrison state in the target frame.

        Fail-closed security & geometric guards (Contract §5.2 Gate 3):
          - Rejects import while an eviction barrier is active or while pages are actively
            unfolded (unless `allow_replace_active=True`).
          - Rejects underdetermined (`M_anc < D`) or rank-deficient anchor sets
            (`s_min / s_max < min_anchor_cond_ratio`) unless `allow_rank_deficient=True`.
          - Rejects misaligned or distorted anchor sets exceeding `max_anchor_rel_err` or
            `max_gram_rel_err` (pass `None` only for explicit noise-sweep diagnostics).
          - Note: anchor alignment detects overdetermined coordinate-frame mismatch, NOT
            clean-anchor semantic poisoning; use `verified_hybrid_vault_pool` with grounded
            probes (`m_probe >= 4`) before pooling untrusted imported vaults.
        """
        _require(
            self._eviction_barrier_depth == 0,
            "Cannot import portable vault while eviction barrier is active!",
        )
        _require(
            bool(allow_replace_active) or len(self._active_unfolded_ids) == 0,
            "Cannot replace archive via import_portable_vault while pages are actively unfolded "
            "(refold active pages first or pass allow_replace_active=True)",
        )
        _require(
            int(self.cfg.time_cell_dim) == 0,
            "import_portable_vault is unsupported when target time_cell_dim > 0 (Q in O(D) would mix time/content axes)",
        )
        decoded = decode_portable_vault_bytes(vault_bytes)
        try:
            vault_tcd = int(decoded.get("archive_meta", {}).get("time_cell_dim", 0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Malformed vault archive_meta 'time_cell_dim': {exc}") from exc
        _require(
            vault_tcd == 0,
            "import_portable_vault is unsupported for vaults with time_cell_dim > 0",
        )
        D_v = int(decoded["ambient_dim"])
        _require(D_v == self.dim, f"Vault ambient_dim={D_v} does not match archive dim={self.dim}")

        source_anchors = decoded["anchor_states"]
        target_anchors = np.asarray(local_anchor_states, dtype=np.float64)
        _require(bool(np.all(np.isfinite(target_anchors))), "local_anchor_states contains non-finite values")

        src_rank, src_cond = compute_anchor_rank_and_cond(source_anchors)
        tgt_rank, tgt_cond = compute_anchor_rank_and_cond(target_anchors)
        eff_rank = src_rank if src_rank <= tgt_rank else tgt_rank
        eff_cond = src_cond if src_cond <= tgt_cond else tgt_cond

        Q, orth_err, anchor_rel_err = fit_orthogonal_procrustes(
            source_anchors,
            target_anchors,
            proper_rotation_only=proper_rotation_only,
            allow_rank_deficient=allow_rank_deficient,
            min_anchor_cond_ratio=min_anchor_cond_ratio,
            max_anchor_rel_err=max_anchor_rel_err,
        )

        G_src = source_anchors @ source_anchors.T
        G_tgt = target_anchors @ target_anchors.T
        g_den = float(np.linalg.norm(G_src, ord="fro"))
        gram_rel_err = float(np.linalg.norm(G_tgt - G_src, ord="fro")) / (g_den if g_den > 1e-12 else 1.0)
        if max_gram_rel_err is not None:
            _require(
                gram_rel_err <= float(max_gram_rel_err),
                f"Portable vault anchor Gram distortion exceeds gate: gram_rel_err={gram_rel_err:.4f} > {float(max_gram_rel_err):.4f}",
            )

        # Stage & validate ALL decoded pages (including per-page SHA-256 & finiteness) atomically
        # BEFORE mutating `self._pages` so failed imports leave the archive completely intact!
        staged = FoldCoreArchive(self.cfg)
        if "organism_payload" in decoded:
            # Unlike noisy KV anchors, calibration axes must determine an exact O(D)
            # chart, including parity. Match the chart used to transport ordinary pages.
            verify_orthogonal_matrix(source_anchors, tol=1e-12)
            _require(np.allclose(source_anchors @ Q.T, target_anchors, atol=1e-12, rtol=0),
                     "incompatible organism calibration parity or axes")
            staged._organisms = OrganismBank.unpack(decoded["organism_payload"], target_anchors,
                                                    reference_frame)
        seen_pids: set[int] = set()
        max_o_err = self.max_gauge_orth_err
        max_d_err = self.max_gauge_det_err
        for p_rec in decoded["pages"]:
            pid = int(p_rec["page_id"])
            _require(pid >= 0 and pid not in seen_pids, f"Invalid or duplicate page_id in vault: {pid}")
            seen_pids.add(pid)
            pos_i = int(p_rec["content_frame_pos"])
            K_src = p_rec["keys"]
            V_src = p_rec["values"]
            R_src = p_rec["gauge_fold_op"]
            z_src = p_rec["gauge_fold_offset"]
            _require(
                bool(np.all(np.isfinite(K_src))) and bool(np.all(np.isfinite(V_src))) and bool(np.all(np.isfinite(R_src))),
                f"Vault page {pid} contains non-finite entries",
            )
            sha_src_calc = _page_content_sha256(K_src, V_src, R_src, pos_i, z_src)
            _require(
                sha_src_calc == str(p_rec["folded_state_sha256"]),
                f"Vault page {pid} per-page SHA-256 integrity mismatch!",
            )

            K_rot = np.ascontiguousarray(K_src @ Q.T, dtype=np.float64)
            V_rot = np.ascontiguousarray(V_src @ Q.T, dtype=np.float64)
            R_rot = np.ascontiguousarray(Q @ R_src @ Q.T, dtype=np.float64)
            o_err, d_err = verify_orthogonal_matrix(R_rot, require_special=True, tol=1e-10)
            if o_err > max_o_err:
                max_o_err = o_err
            if d_err > max_d_err:
                max_d_err = d_err
            raw_m = np.mean(K_rot, axis=0)
            z_rot = None if z_src is None else Q @ z_src
            if z_rot is not None:
                _require(bool(np.isfinite(z_rot).all()), "non-finite transformed offset")
            sha_new = _page_content_sha256(K_rot, V_rot, R_rot, pos_i, z_rot)
            _require(bool(np.isfinite(raw_m).all()) and bool(np.isfinite(V_rot).all()),
                     "non-finite transformed page")
            entry = _ColdPageEntry(
                page_id=pid, keys=K_rot, values=V_rot, raw_mean=raw_m,
                centroid_cold=_unit_vec(raw_m), gauge_fold_op=R_rot, gauge_fold_offset=z_rot,
                content_frame_pos=pos_i, folded_state_sha256=sha_new, nematic_sketch=None,
            )
            if staged.cfg.radar_mode == "causal_sherman_morrison":
                entry.centroid_cold, entry.sm_info_gain = staged._update_sherman_morrison_online(raw_m)
            staged._pages[pid] = entry
            staged._page_id_order.append(pid)
            staged._next_page_id = max(staged._next_page_id, pid + 1)

        # Include every fallible factorization and the random draw in staging.
        # A rejected import must not advance the caller's RNG or change live pages.
        if not staged._pages:
            # v0.2.2 retains dormant SM query buffers across an empty import.
            # No queries consume them until the next nonempty index rebuild.
            staged._sm_Mc = self._sm_Mc
            staged._sm_m_norms = self._sm_m_norms
        staged._rebuild_cold_index()
        staged.rng.bit_generator.state = self.rng.bit_generator.state
        n_imp = staged.n_retained_pages
        if n_imp:
            r_init = float(self.cfg.c0_r_gap_rest) if float(self.cfg.c0_r_gap_rest) > 0.0 else 0.01
            phases = staged.rng.uniform(0.0, 2.0 * math.pi, size=n_imp)
            staged._w_radar = r_init * (np.cos(phases) + 1j * np.sin(phases))

        # Publish the new archive state while preserving cumulative telemetry
        # and the identity of the externally accessible generator.
        self.rng.bit_generator.state = staged.rng.bit_generator.state
        for field in ("_organisms", "_pages", "_page_id_order", "_next_page_id", "_active_unfolded_ids",
                      "_index_dirty", "_bath_mean", "_pullback_W", "_cold_centroids_mat",
                      "_cold_index_pr_cached", "_sm_P", "_sm_S", "_sm_cum_logdet",
                      "_sm_sum_raw", "_sm_count", "_sm_Mc", "_sm_m_norms", "_w_radar"):
            setattr(self, field, getattr(staged, field))
        self.max_gauge_orth_err = max_o_err
        self.max_gauge_det_err = max_d_err
        self.last_import_procrustes_residual = float(orth_err)
        self.last_import_anchor_rel_err = float(anchor_rel_err)
        self.last_import_gram_rel_err = float(gram_rel_err)
        self.last_import_anchor_rank = int(eff_rank)
        self.last_import_anchor_cond_ratio = float(eff_cond)
        return PortableVaultHeader(
            format_version=VAULT_FORMAT_VERSION,
            ambient_dim=self.dim,
            n_pages=self.n_retained_pages,
            anchor_gram_sha256=str(decoded["anchor_gram_sha256"]),
            procrustes_residual=float(orth_err),
        )

    def memory_byte_accounting(self) -> dict[str, int]:
        """Exact transparent mode-specific float64 byte accounting across Cold store and Hot radar index.

        Reports both the mode-specific logical hot-index footprint (``hot_radar_index_bytes`` /
        ``hot_resident_total_bytes``) and the actual allocated NumPy array storage retained on
        the instance (``hot_allocated_arrays_bytes``).
        """
        P = self.n_retained_pages
        tot_tok = self.total_archived_tokens
        mode = self.cfg.radar_mode
        if mode == "random":
            hot_centroids_bytes = 0
            hot_sketch_bytes = 0
            hot_pullback_bytes = 0
        elif mode == "mean_pool":
            hot_centroids_bytes = P * self.dim * 8
            hot_sketch_bytes = 0
            hot_pullback_bytes = 0
        elif mode == "centered_only":
            hot_centroids_bytes = P * self.dim * 8
            hot_sketch_bytes = 0
            hot_pullback_bytes = self.dim * 8
        else:
            hot_centroids_bytes = P * self.dim * 8
            sk_r = int(self.cfg.sketch_rank) if mode == "coherence_capital_nematic" else 0
            sk_dim = (self.dim + 1) if bool(self.cfg.use_polar_lift_sketch) else self.dim
            hot_sketch_bytes = P * sk_r * sk_dim * 8
            hot_pullback_bytes = (self.dim * self.dim + self.dim) * 8
        hot_sm_cache_bytes = (P * self.dim + P) * 8 if mode == "causal_sherman_morrison" else 0
        hot_sm_diag_bytes = (self.dim * self.dim) * 8 if mode == "causal_sherman_morrison" else 0
        hot_allocated_arrays = sum(
            arr.nbytes
            for arr in (
                self._bath_mean,
                self._pullback_W,
                self._cold_centroids_mat,
                self._sm_P,
                self._sm_S,
                self._sm_sum_raw,
                self._sm_Mc,
                self._sm_m_norms,
                self._w_radar,
            )
            if arr is not None
        )
        for e in self._pages.values():
            hot_allocated_arrays += e.raw_mean.nbytes + e.centroid_cold.nbytes
            if e.nematic_sketch is not None:
                hot_allocated_arrays += e.nematic_sketch.nbytes
        cold_kv_bytes = tot_tok * 2 * self.dim * 8
        cold_gauge_bytes = P * self.dim * self.dim * 8
        cold_gauge_bytes += sum(e.gauge_fold_offset.nbytes for e in self._pages.values()
                                if e.gauge_fold_offset is not None)
        hot_nominal = hot_centroids_bytes + hot_sketch_bytes + hot_pullback_bytes
        return {
            "n_pages": int(P),
            "total_archived_tokens": int(tot_tok),
            "hot_radar_index_bytes": int(hot_nominal),
            "hot_centroids_only_bytes": int(hot_centroids_bytes),
            "hot_sketch_bytes": int(hot_sketch_bytes),
            "hot_pullback_bytes": int(hot_pullback_bytes),
            "hot_sm_cache_bytes": int(hot_sm_cache_bytes),
            "hot_sm_diag_bytes": int(hot_sm_diag_bytes),
            "hot_resident_total_bytes": int(hot_nominal + hot_sm_cache_bytes),
            "hot_allocated_arrays_bytes": int(hot_allocated_arrays),
            "cold_kv_payload_bytes": int(cold_kv_bytes),
            "cold_gauge_ops_bytes": int(cold_gauge_bytes),
            **({"organism_bank_bytes": len(self._organisms.pack(self._organisms.axes))}
               if self._organisms is not None else {}),
        }


class LivingMindArchiveAdapter:
    """
    Live Two-Tier Virtual-Memory Docking Adapter coupling an unmodified Stage S4/S5
    `LivingMindS4Body` / `LivingMindS5Body` (`d435_body.py` / `d436_body.py`, Hot tier,
    bounded `M_fast + M_outer` oscillator registers) to `FoldCoreArchive` (Cold tier).

    Zero mutation to `foundation/` bodies: operates purely through the body's public
    methods (`present_and_learn`, `query_recall`) and contiguous register arrays (`T_key`,
    `K`, `T_val`, `V`), preserving `I_outer` commit slots and Stage S5 `wire.live_om_a`
    generators identically (`0.0` drift, verified fail-closed!) and enforcing Tip #6
    eviction barriers around adaptive settling ticks (`t_stop`). Note: `query_two_tier_recall`
    restores the four paging-slice register arrays (`T_key, K, T_val, V`) on exit while
    leaving live oscillator state `w` and body read-counters updated by `query_recall`.
    """

    def __init__(
        self,
        body: Any,
        archive: FoldCoreArchive,
        *,
        paging_slots: int = 64,
        page_size: int = 16,
    ) -> None:
        self.body = body
        self.archive = archive
        self.dim = int(body.dim)
        _require(self.dim == archive.dim, f"body dim {self.dim} != archive dim {archive.dim}")
        self.M_fast = int(body.M_fast)
        self.paging_slots = int(paging_slots)
        self.page_size = int(page_size)
        _require(self.paging_slots >= self.page_size and self.paging_slots < self.M_fast,
                 f"paging_slots={self.paging_slots} must satisfy page_size <= paging_slots < M_fast={self.M_fast}")
        self.working_slots = self.M_fast - self.paging_slots
        self._page_slice = slice(self.working_slots, self.M_fast)

        self._buf_keys: list[Float64Array] = []
        self._buf_vals: list[Float64Array] = []
        self._buf_gauge_ops: list[Float64Array] = []
        self._stream_pos: int = 0

        self.hot_hits: int = 0
        self.cold_unfold_recalls: int = 0
        self.max_outer_drift_during_paging: float = 0.0
        self.max_wire_live_om_drift_during_paging: float = 0.0
        self.outer_arrays_compared_count: int = 0
        self.wire_live_om_arrays_compared_count: int = 0

    def _snapshot_wire_live_om(self) -> Optional[dict[Any, tuple[str, Any]]]:
        """
        Snapshot Stage S5 (`d436_body.py`) active Lie-algebra generators `body.wire.live_om_a`
        when present so paging verifies exact `0.0` mutation on live gauge algebra state too.
        Accepts any `collections.abc.Mapping` (including empty `{}` so later added keys are
        caught!) and snapshots nested mappings by key rather than iteration order (v0.2.2 P2-8).
        """
        wire = getattr(self.body, "wire", None)
        live_om = getattr(wire, "live_om_a", None) if wire is not None else None
        if not isinstance(live_om, AbcMapping):
            return None
        snap: dict[Any, tuple[str, Any]] = {}
        for tid, mats in live_om.items():
            if isinstance(mats, AbcMapping):
                snap[tid] = ("map", {k: np.asarray(v, dtype=np.float64).copy() for k, v in mats.items()})
            elif isinstance(mats, (list, tuple)):
                snap[tid] = ("seq", [np.asarray(m, dtype=np.float64).copy() for m in mats])
            else:
                snap[tid] = ("arr", np.asarray(mats, dtype=np.float64).copy())
        return snap

    def _check_wire_live_om_drift(self, snap: Optional[dict[Any, tuple[str, Any]]]) -> None:
        """
        Fail-closed Stage S5 `wire.live_om_a` drift verifier: treats lost mapping, missing/added
        keys (including keys added to an initially empty mapping), nested-mapping key mismatch,
        length/shape mismatch, or any non-finite (`NaN`/`Inf`) entry as `drift = math.inf`,
        and counts every compared array into `wire_live_om_arrays_compared_count`.
        """
        if snap is None:
            return
        wire = getattr(self.body, "wire", None)
        live_om = getattr(wire, "live_om_a", None) if wire is not None else None
        if not isinstance(live_om, AbcMapping) or set(live_om.keys()) != set(snap.keys()):
            self.max_wire_live_om_drift_during_paging = math.inf
            return
        drift = 0.0
        for tid, (kind, old_val) in snap.items():
            if tid not in live_om:
                drift = math.inf
                break
            cur = live_om[tid]
            pairs: list[tuple[Float64Array, Float64Array]] = []
            if kind == "map":
                if not isinstance(cur, AbcMapping) or set(cur.keys()) != set(old_val.keys()):
                    drift = math.inf
                    break
                for k_in, a_old in old_val.items():
                    pairs.append((a_old, np.asarray(cur[k_in], dtype=np.float64)))
            elif kind == "seq":
                if not isinstance(cur, (list, tuple)) or len(cur) != len(old_val):
                    drift = math.inf
                    break
                for a_old, m_cur in zip(old_val, cur):
                    pairs.append((a_old, np.asarray(m_cur, dtype=np.float64)))
            else:
                if isinstance(cur, (AbcMapping, list, tuple)):
                    drift = math.inf
                    break
                pairs.append((old_val, np.asarray(cur, dtype=np.float64)))
            for a_old, a_cur in pairs:
                self.wire_live_om_arrays_compared_count += 1
                if a_old.shape != a_cur.shape:
                    drift = math.inf
                    break
                if a_old.size > 0:
                    diff_arr = np.abs(a_cur - a_old)
                    if not bool(np.all(np.isfinite(diff_arr))):
                        drift = math.inf
                        break
                    d_now = float(np.max(diff_arr))
                    if d_now > drift:
                        drift = d_now
            if not math.isfinite(drift):
                break
        if (not math.isfinite(drift)) or drift > self.max_wire_live_om_drift_during_paging:
            self.max_wire_live_om_drift_during_paging = drift

    def _clear_hot_slice(self, sl: slice, rng_use: np.random.Generator) -> None:
        """Reset evicted fast registers cleanly back to birth-norm idle state (zero `I_outer` touch)."""
        n_clr = int(sl.stop - sl.start)
        birth_dirs = _row_unit_normalize(rng_use.standard_normal((n_clr, self.dim)))
        b_norm = float(self.body.cfg.birth_trace_norm)
        self.body.T_key[sl] = birth_dirs * b_norm
        self.body.K[sl] = birth_dirs
        self.body.T_val[sl] = 0.0
        self.body.V[sl] = 0.0

    def ingest_fact(
        self,
        key_raw: Float64Array,
        val_raw: Float64Array,
        *,
        gauge_op: Optional[Float64Array] = None,
        learn_in_hot_body: bool = True,
        rng_use: Optional[np.random.Generator] = None,
    ) -> Optional[ArchivePageDescriptor]:
        """
        Ingest one `(key, value)` fact into the live Hot working tier; automatically folds
        a Cold page through an atomic eviction barrier once `page_size` facts accumulate.
        """
        k_raw = np.asarray(key_raw, dtype=np.float64).ravel().copy()
        v_raw = np.asarray(val_raw, dtype=np.float64).ravel().copy()
        self._buf_keys.append(k_raw)
        self._buf_vals.append(v_raw)
        if gauge_op is not None:
            self._buf_gauge_ops.append(np.asarray(gauge_op, dtype=np.float64))

        if learn_in_hot_body:
            self.body.present_and_learn(_unit_vec(k_raw), _unit_vec(v_raw), commit_broadcast=0.0, rng_use=rng_use)

        self._stream_pos += 1
        if len(self._buf_keys) >= self.page_size:
            return self.flush_episode_to_cold(rng_use=rng_use)
        return None

    def _snapshot_outer(self) -> Optional[tuple[Float64Array, Float64Array, Float64Array, Float64Array]]:
        """Snapshot ALL four `I_outer` register arrays (`K`, `T_key`, `V`, `T_val`) to verify exact 0.0 drift."""
        if int(self.body.M_outer) <= 0:
            return None
        sl_o = slice(self.M_fast, None)
        return (
            self.body.K[sl_o].copy(),
            self.body.T_key[sl_o].copy(),
            self.body.V[sl_o].copy(),
            self.body.T_val[sl_o].copy(),
        )

    def _check_outer_drift(
        self,
        snap: Optional[tuple[Float64Array, Float64Array, Float64Array, Float64Array]],
    ) -> None:
        """
        Fail-closed `I_outer` drift verifier across all 4 arrays (`K, T_key, V, T_val`):
        treats shape mismatch or any non-finite (`NaN`/`Inf`) entry as `drift = math.inf`
        and counts every compared array into `outer_arrays_compared_count`.
        """
        if snap is None:
            return
        sl_o = slice(self.M_fast, None)
        cur_tuple = (
            self.body.K[sl_o],
            self.body.T_key[sl_o],
            self.body.V[sl_o],
            self.body.T_val[sl_o],
        )
        drift = 0.0
        for cur_arr, old_arr in zip(cur_tuple, snap):
            self.outer_arrays_compared_count += 1
            if cur_arr.shape != old_arr.shape:
                drift = math.inf
                break
            if old_arr.size > 0:
                diff_arr = np.abs(cur_arr - old_arr)
                if not bool(np.all(np.isfinite(diff_arr))):
                    drift = math.inf
                    break
                d_now = float(np.max(diff_arr))
                if d_now > drift:
                    drift = d_now
        if (not math.isfinite(drift)) or drift > self.max_outer_drift_during_paging:
            self.max_outer_drift_during_paging = drift

    def flush_episode_to_cold(
        self,
        *,
        clear_hot_working: bool = True,
        rng_use: Optional[np.random.Generator] = None,
    ) -> Optional[ArchivePageDescriptor]:
        """Atomically fold the current working episode into Cold tier and reclaim Hot working slots."""
        if len(self._buf_keys) == 0:
            return None
        rng = self.archive.rng if rng_use is None else rng_use
        K_blk = np.ascontiguousarray(np.vstack(self._buf_keys), dtype=np.float64)
        V_blk = np.ascontiguousarray(np.vstack(self._buf_vals), dtype=np.float64)
        R_super = (
            compose_so_d_chain(self._buf_gauge_ops, self.dim)
            if len(self._buf_gauge_ops) > 0
            else None
        )
        start_pos = self._stream_pos - len(self._buf_keys)

        outer_snap = self._snapshot_outer()
        wire_snap = self._snapshot_wire_live_om()
        self.archive.begin_eviction_barrier()
        try:
            desc = self.archive.fold_episode_page(
                K_blk,
                V_blk,
                gauge_fold_op=R_super,
                content_frame_pos=start_pos,
            )
            self._buf_keys.clear()
            self._buf_vals.clear()
            self._buf_gauge_ops.clear()
            if clear_hot_working:
                # Clear ALL fast registers `[0:M_fast]` (including paging slab where `present_and_learn`
                # may have recruited slots!) while leaving `I_outer` `[M_fast:]` strictly untouched (`0.0` drift!)
                self._clear_hot_slice(slice(0, self.M_fast), rng)
        finally:
            self.archive.end_eviction_barrier()

        self._check_outer_drift(outer_snap)
        self._check_wire_live_om_drift(wire_snap)
        return desc

    def query_two_tier_recall(
        self,
        query_raw: Float64Array,
        *,
        top_k_pages: int = 2,
        check_hot_first: bool = True,
        adaptive_settle: bool = False,
        rng_use: Optional[np.random.Generator] = None,
    ) -> dict[str, Any]:
        """
        True two-tier physical `C0` recall (LITERAL ZERO `argmax`!):
          1. Optionally query Hot `LivingMindS4Body` first with familiarity gate.
          2. On Hot miss (or explicit cold lookup), select up to `top_k_pages` via zero-`argmax`
             `C0` Cold-Index Coherence Capital radar.
          3. Unfold exact `(keys, values)` into the bounded Hot paging slab under a Tip #6
             eviction barrier guarding `t_stop` settling, execute real unmodified
             `body.query_recall(query_raw)`, release barrier, and refold cleanly!
        """
        q_raw = np.asarray(query_raw, dtype=np.float64).ravel()
        _require(int(q_raw.shape[0]) == self.dim, f"query_raw dim mismatch: {q_raw.shape[0]} vs {self.dim}")
        raw_norm = float(np.linalg.norm(q_raw))
        q_u = (q_raw / raw_norm) if raw_norm > 1e-12 else np.zeros(self.dim, dtype=np.float64)
        rng = self.archive.rng if rng_use is None else rng_use

        if check_hot_first and raw_norm > float(self.archive.cfg.min_query_norm_gate) and int(self.body.n_in_use()) > 0:
            hot_res = self.body.query_recall(
                q_u,
                require_in_use=True,
                familiarity_gate=True,
                adaptive_settle=bool(adaptive_settle),
                rng_use=rng,
            )
            if int(hot_res["n_lit"]) == 1:
                self.hot_hits += 1
                return {
                    **hot_res,
                    "source": "hot",
                    "selected_page_ids": [],
                    "unfolded_n_tokens": 0,
                }

        if self.archive.n_retained_pages == 0:
            return {
                "y_out": np.zeros(self.dim, dtype=np.float64),
                "n_lit": 0,
                "n_lit_fast": 0,
                "n_lit_outer": 0,
                "lit_power_sum": 0.0,
                "t_stop": 0,
                "source": "empty_archive",
                "selected_page_ids": [],
                "unfolded_n_tokens": 0,
            }

        max_pages_fit = self.paging_slots // self.page_size
        k_use = int(top_k_pages) if int(top_k_pages) <= max_pages_fit else max_pages_fit
        _require(k_use >= 1, "paging_slots too small to unfold even one page")

        # Tip #4: pass unnormalized `q_raw` directly so `radar_select_pages` preserves physical
        # amplitude & familiarity energy gating (NEVER normalize away dim/OOD queries!)
        descs = self.archive.radar_select_pages(q_raw, top_k=k_use, rng_use=rng)
        sel_ids = [d.page_id for d in descs]
        if len(sel_ids) == 0:
            return {
                "y_out": np.zeros(self.dim, dtype=np.float64),
                "n_lit": 0,
                "n_lit_fast": 0,
                "n_lit_outer": 0,
                "lit_power_sum": 0.0,
                "t_stop": 0,
                "source": "radar_abstained",
                "selected_page_ids": [],
                "unfolded_n_tokens": 0,
            }

        # Hold eviction barrier and refcount guard across unfold, snapshots, mount, and live C0
        # settling window (Tip #6 + v0.2.2 P2-10: zero refcount leak even if snapshot/copy raises!).
        # Nested-barrier contract (R3 P2-18): if an outer caller already holds an eviction barrier,
        # refold_pages is intentionally deferred so the outer barrier is never violated; the outer
        # caller owns releasing `selected_page_ids` once its outer barrier closes.
        sl = self._page_slice
        unfolded_ok = False
        saved_slice: Optional[tuple[Float64Array, Float64Array, Float64Array, Float64Array]] = None
        barrier_entered = False
        body_exc = False
        outer_snap = None
        wire_snap = None
        n_unf = 0
        try:
            K_u, V_u = self.archive.unfold_pages_exact(sel_ids)
            unfolded_ok = True
            n_unf = int(K_u.shape[0])
            if n_unf > self.paging_slots:
                raise ValueError(f"Unfolded {n_unf} tokens exceed paging_slots={self.paging_slots}")

            saved_slice = (
                self.body.T_key[sl].copy(),
                self.body.K[sl].copy(),
                self.body.T_val[sl].copy(),
                self.body.V[sl].copy(),
            )
            outer_snap = self._snapshot_outer()
            wire_snap = self._snapshot_wire_live_om()

            self.archive.begin_eviction_barrier()
            barrier_entered = True
            self._clear_hot_slice(sl, rng)
            mount_sl = slice(sl.start, sl.start + n_unf)
            if getattr(self.body, "metric_pullback", None) is not None:
                K_mount = np.vstack([self.body.metric_pullback.apply_unit(K_u[i]) for i in range(n_unf)])
            else:
                K_mount = _row_unit_normalize(K_u)
            if getattr(self.body, "metric_pullback", None) is not None and bool(getattr(self.body.cfg, "pullback_values", False)):
                V_mount = np.vstack([self.body.metric_pullback.apply_unit(V_u[i]) for i in range(n_unf)])
            else:
                V_mount = _row_unit_normalize(V_u)
            self.body.T_key[mount_sl] = K_mount * 2.0
            self.body.K[mount_sl] = K_mount
            self.body.T_val[mount_sl] = V_mount * 2.0
            self.body.V[mount_sl] = V_mount

            rec = self.body.query_recall(
                q_u,
                require_in_use=True,
                familiarity_gate=False,
                adaptive_settle=bool(adaptive_settle),
                rng_use=rng,
            )
            self.cold_unfold_recalls += 1
        except Exception:
            body_exc = True
            raise
        finally:
            if barrier_entered:
                self.archive.end_eviction_barrier()
            if saved_slice is not None:
                self.body.T_key[sl] = saved_slice[0]
                self.body.K[sl] = saved_slice[1]
                self.body.T_val[sl] = saved_slice[2]
                self.body.V[sl] = saved_slice[3]
            if unfolded_ok and (not self.archive.eviction_barrier_active):
                if body_exc:
                    try:
                        self.archive.refold_pages(sel_ids)
                    except Exception:
                        pass
                else:
                    self.archive.refold_pages(sel_ids)

        self._check_outer_drift(outer_snap)
        self._check_wire_live_om_drift(wire_snap)

        return {
            **rec,
            "source": "cold_unfold",
            "selected_page_ids": sel_ids,
            "unfolded_n_tokens": n_unf,
        }
