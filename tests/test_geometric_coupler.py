"""Unit tests for pure analytical continuous geometric coupling (Weld #3)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from coherence_llm.living.detachable_shell import (
    PurePhysicsCoreBridge,
    _signed_permutation_matrix,
)
from coherence_llm.living.geometric_coupler import (
    AnalyticalSubspaceProjector,
    linear_contract_kv_slots,
)


def test_analytical_projector_exact_o64_reflection_invariance():
    """Reflecting both core basis E and field z by Q in O(64) preserves weights and KV tensors identically."""
    torch.manual_seed(7)
    core_dim = 64
    llm_dim = 128
    site_indices = [0, 1, 2, 3]
    labels = ["Cobalt", "Loric", "Heating", "Cooling"]
    hidden_cols = [torch.randn(llm_dim) for _ in labels]

    proj = AnalyticalSubspaceProjector(
        core_dim=core_dim,
        site_indices=site_indices,
        labels=labels,
        hidden_cols=hidden_cols,
        ridge=1e-4,
    )

    # Continuous non-one-hot superposition field in R^64
    z = torch.zeros(core_dim)
    z[2] = 0.6502
    z[3] = 0.3422
    z[0] = 0.0076
    w_before = proj.forward_site_weights(z.tolist())

    # Synthetic multi-layer KV basis tensors
    n_layers = 4
    slot_k = [[torch.randn(1, 2, 5, 16) for _ in range(n_layers)] for _ in labels]
    slot_v = [[torch.randn(1, 2, 5, 16) for _ in range(n_layers)] for _ in labels]
    hold_k = [torch.randn(1, 2, 5, 16) for _ in range(n_layers)]
    hold_v = [torch.randn(1, 2, 5, 16) for _ in range(n_layers)]

    k_before, v_before = linear_contract_kv_slots(
        weights=w_before.tolist(),
        slot_k_list=slot_k,
        slot_v_list=slot_v,
        hold_k=hold_k,
        hold_v=hold_v,
        held=False,
        coupling_gamma=6.0,
    )

    # Apply exact O(64) reflection Q to both field z and projector basis E
    q_mat = _signed_permutation_matrix(core_dim, shift=7)
    Q = torch.tensor(q_mat, dtype=torch.float32).reshape(core_dim, core_dim)
    assert torch.allclose(Q.T @ Q, torch.eye(core_dim), atol=1e-6)

    z_reflected = (Q @ z).tolist()
    proj.apply_orthogonal_reflection(q_mat)
    w_after = proj.forward_site_weights(z_reflected)

    k_after, v_after = linear_contract_kv_slots(
        weights=w_after.tolist(),
        slot_k_list=slot_k,
        slot_v_list=slot_v,
        hold_k=hold_k,
        hold_v=hold_v,
        held=False,
        coupling_gamma=6.0,
    )

    assert (w_before - w_after).abs().max().item() < 1e-6
    for li in range(n_layers):
        assert (k_before[li] - k_after[li]).abs().max().item() < 1e-6
        assert (v_before[li] - v_after[li]).abs().max().item() < 1e-6


def test_reverse_sensory_projector_recovers_concept_amid_off_manifold_function_words():
    """Subspace-coherence reverse sensing isolates the concept hidden state amid high-norm distractors."""
    torch.manual_seed(13)
    core_dim = 64
    llm_dim = 256
    labels = ["Harbor", "Ridge", "Spire", "Beacon"]
    # Orthonormal concept subspace inside R^256
    Q_full, _ = torch.linalg.qr(torch.randn(llm_dim, 12))
    hidden_cols = [Q_full[:, i] * 4.0 for i in range(4)]

    proj = AnalyticalSubspaceProjector(
        core_dim=core_dim,
        site_indices=[0, 1, 2, 3],
        labels=labels,
        hidden_cols=hidden_cols,
        ridge=1e-4,
    )

    # Sequence: 3 high-norm off-manifold function-word hidden states + 1 noisy "Spire" concept state
    distractor_1 = Q_full[:, 5] * 25.0
    distractor_2 = Q_full[:, 6] * 30.0
    noisy_spire = hidden_cols[2] + 0.15 * Q_full[:, 7]
    distractor_3 = Q_full[:, 8] * 20.0

    z_sensed, peak_lbl, peak_score, coh = proj.sense_hidden_sequence(
        [distractor_1, distractor_2, noisy_spire, distractor_3]
    )
    assert peak_lbl == "Spire"
    # Centered 4-simplex pseudoinverse maps h_i - mean(h) to e_i - (1/4)sum(e), peak = sqrt(3)/2 ~= 0.8660
    assert peak_score > 0.85
    assert coh > 0.85
    assert abs(sum(x * x for x in z_sensed) ** 0.5 - 1.0) < 1e-5


def test_linear_contract_kv_slots_hold_gate_is_exact():
    """When held=True or active mass is zero, contraction routes strictly to the silence KV basis."""
    slot_k = [[torch.ones(1, 2, 5, 8) * 9.0]]
    slot_v = [[torch.ones(1, 2, 5, 8) * 9.0]]
    hold_k = [torch.ones(1, 2, 5, 8) * -3.0]
    hold_v = [torch.ones(1, 2, 5, 8) * -2.0]

    k_h, v_h = linear_contract_kv_slots(
        weights=[1.0],
        slot_k_list=slot_k,
        slot_v_list=slot_v,
        hold_k=hold_k,
        hold_v=hold_v,
        held=True,
    )
    assert torch.allclose(k_h[0], hold_k[0])
    assert torch.allclose(v_h[0], hold_v[0])

    k_z, v_z = linear_contract_kv_slots(
        weights=[0.0],
        slot_k_list=slot_k,
        slot_v_list=slot_v,
        hold_k=hold_k,
        hold_v=hold_v,
        held=False,
    )
    assert torch.allclose(k_z[0], hold_k[0])
    assert torch.allclose(v_z[0], hold_v[0])


def test_compiled_u10_continuous_field_and_o64_reflection_bridge_if_available():
    """If frozen U10 is mounted, verify continuous field contraction + O(64) reflection roundtrip."""
    u10_root = os.environ.get("COHERENCE_CORE_U10_ROOT")
    if not u10_root or not Path(u10_root).is_dir():
        pytest.skip("COHERENCE_CORE_U10_ROOT not set")

    core = PurePhysicsCoreBridge(core_root=u10_root, enable_u10=True)
    try:
        core.teach_fact("France", "Cobalt", repeats=3)
        core.teach_fact("Harbor", "Ridge", repeats=3)
        q_fr = core._basis(core._lookup_site("France"))
        held_0, _, marg_0, probs_0 = core._org.step_predict_cut(q_fr, read_cut_mask=0)
        assert not held_0 and marg_0 > 0.5

        d0, d1, n_bytes = core.reflect_checkpoint_roundtrip(shift=5)
        assert d0 == d1
        assert n_bytes > 0

        # After wake_reflected(decode_mode=1), live state digest and continuous field match bit-for-bit
        held_1, _, marg_1, probs_1 = core._org.step_predict_cut(q_fr, read_cut_mask=0)
        assert held_1 == held_0
        assert abs(marg_1 - marg_0) < 1e-9
        assert max(abs(a - b) for a, b in zip(probs_0, probs_1)) < 1e-9
    finally:
        core.close()
