"""Zone-2 integration. The raw path never supplies attention weights or a coverage claim."""

import numpy as np
import pytest
import torch

from coherence_llm.foldcore_archive import AffineGaugePacket, fold_packets, spherical_turn
from coherence_llm.memory import MonoidFoldConfig, MonoidFoldLayer
from coherence_llm.portable import PortableVault


def packets(count):
    e = np.eye(4)
    return [AffineGaugePacket(spherical_turn(e[i % 4], e[(i + 1) % 4]), e[i % 4] / 3.)
            for i in range(count)]


def test_bin_paths_merge_and_invalidate_on_edit():
    layer = MonoidFoldLayer(layer_idx=0, head_dim=4, config=MonoidFoldConfig(
        sink_tokens=1, exact_window=2, retain_evicted=True))
    rows = torch.ones(1, 1, 7, 4)
    actions = packets(7)
    layer.append_tokens(rows[:, :, :3], rows[:, :, :3], path_packets=actions[:3])
    layer.append_tokens(rows[:, :, 3:], rows[:, :, 3:], path_packets=actions[3:])
    p = layer.bins[0].path_packet
    expected = fold_packets(actions[1:5], 4)
    np.testing.assert_allclose(p.R, expected.R)
    np.testing.assert_allclose(p.z, expected.z)
    before = layer.folded_state_hash()
    layer.unfold_retained_indices([1], strict=True)
    assert layer.bins[0].path_packet is None
    layer.refold_all()
    assert layer.folded_state_hash() == before
    layer.unfold_retained_indices([0])
    assert layer.bins[0].path_packet is None
    with pytest.raises(ValueError):
        layer.rebuild_path_packets(actions[1:5])
    layer.refold_all()
    assert layer.bins[0].path_packet is None
    with pytest.raises(ValueError):
        layer.rebuild_path_packets(actions[:3])
    layer.rebuild_path_packets(actions[1:5])
    assert layer.folded_state_hash() == before


def test_no_silent_gap_or_missing_packet_inference():
    config = MonoidFoldConfig(sink_tokens=0, exact_window=1, retain_evicted=True)
    layer = MonoidFoldLayer(layer_idx=0, head_dim=4, config=config)
    row = torch.ones(1, 1, 1, 4)
    with pytest.raises(ValueError):
        layer.append_tokens(row, row, path_packets=[])
    layer.append_tokens(row, row, path_packets=packets(1))
    layer.append_tokens(row, row)
    layer.append_tokens(row, row, path_packets=packets(1))
    assert layer.bins[0].path_packet is None
    layer.reset()
    rows = row.expand(1, 1, 3, 4)
    layer.append_tokens(rows, rows, path_packets=packets(3), positions=torch.tensor([0., 2., 3.]))
    assert layer.bins[0].path_packet is None
    with pytest.raises(ValueError):
        layer.rebuild_path_packets(packets(2))


def test_vault_paths_float64_integrity_and_frame_direction(tmp_path):
    p = fold_packets(packets(2), 4)
    vault = PortableVault.from_latents({0: np.eye(4)}, path_packets={0: p})
    legacy = PortableVault.from_latents({0: np.eye(4)})
    assert "path_layers" not in legacy._meta_core()
    assert legacy.sha256 != vault.sha256
    f = vault.save(tmp_path / "path.npz")
    loaded = PortableVault.load(f)
    assert loaded.verify_integrity()
    np.testing.assert_array_equal(loaded.path_packets[0].z, p.z)
    q = np.eye(4)[[1, 2, 3, 0]]
    rotated = loaded.transport_with_matrix({0: q.T})
    np.testing.assert_array_equal(rotated.layer_arrays[0], q.T)
    np.testing.assert_array_equal(rotated.path_packets[0].z, q @ p.z)
    np.testing.assert_array_equal(rotated.path_packets[0].R, q @ p.R @ q.T)
    for maps in ({}, {0: 2*q}):
        with pytest.raises(ValueError):
            loaded.transport_with_matrix(maps)
    with pytest.raises(ValueError):
        loaded.transport_with_matrix({0: q}, biases_by_layer={0: np.ones(4)})
    with pytest.raises(ValueError):
        loaded.transport_with_aligner(None, layer_idx=0)
    with np.load(f, allow_pickle=False) as z:
        data = dict(z)
    data["path_z_0"].view(np.uint64)[0] ^= np.uint64(1)
    np.savez(f, **data)
    with pytest.raises(ValueError, match="SHA-256"):
        PortableVault.load(f)
    with pytest.raises(ValueError, match="SHA-256"):
        PortableVault.load(f, verify=False)
    del data["path_z_0"]
    np.savez(f, **data)
    with pytest.raises(ValueError):
        PortableVault.load(f, verify=False)


def test_invalid_product_drops_only_the_sidecar():
    layer = MonoidFoldLayer(layer_idx=0, head_dim=2, config=MonoidFoldConfig(
        sink_tokens=0, exact_window=1, retain_evicted=True))
    packet = AffineGaugePacket((1 + 3e-11) * np.eye(2), np.zeros(2))
    rows = torch.ones(1, 1, 3, 2)
    layer.append_tokens(rows, rows, path_packets=[packet]*3)
    assert layer.bins[0].path_packet is None
    assert layer.conserved_mass == layer.total_tokens == 3
    assert layer.n_retained == layer.evicted_tokens == 2
    assert torch.equal(layer.bins[0].sum_k, rows[:, :, :2].sum(dim=2))


def test_strict_journal_excludes_additional_unfolds():
    layer = MonoidFoldLayer(layer_idx=0, head_dim=4, config=MonoidFoldConfig(
        sink_tokens=0, exact_window=1, retain_evicted=True))
    rows = torch.ones(1, 1, 4, 4)
    layer.append_tokens(rows, rows, path_packets=packets(4))
    before = layer.folded_state_hash()
    layer.unfold_retained_indices([0], strict=True)
    with pytest.raises(RuntimeError, match="strict journal"):
        layer.unfold_retained_indices([2])
    layer.refold_all()
    assert layer.conserved_mass == 4 and before == layer.folded_state_hash()
    layer.rebuild_path_packets(packets(3))


def test_infinite_positions_cannot_form_a_path():
    layer = MonoidFoldLayer(layer_idx=0, head_dim=4, config=MonoidFoldConfig(
        sink_tokens=0, exact_window=1, retain_evicted=True))
    rows = torch.ones(1, 1, 3, 4)
    positions = torch.tensor([float("inf"), float("inf"), 1.])
    with pytest.raises(ValueError, match="finite position"):
        layer.append_tokens(rows, rows, path_packets=packets(3), positions=positions)
    assert layer.total_tokens == 0
    layer.append_tokens(rows, rows, positions=positions)
    with pytest.raises(ValueError, match="Discontinuous"):
        layer.rebuild_path_packets(packets(2))


def test_npz_rejects_validly_digested_noncanonical_bank(tmp_path):
    import json
    from coherence_llm.portable.vault import _compute_digest

    vault = PortableVault.from_latents({0: np.eye(4)}, path_packets={0: packets(1)[0]})
    arrays = vault._packed_arrays()
    arrays["layer_0"] = arrays["layer_0"].astype(np.float64)
    meta = vault._meta_core()
    env = dict(meta=meta, sha256=_compute_digest(meta, arrays))
    filename = tmp_path / "noncanonical.npz"
    np.savez(filename, manifest_json=np.array(json.dumps(env)), **arrays)
    with pytest.raises(ValueError, match="float32"):
        PortableVault.load(filename)


def test_root_lazy_exports_still_resolve():
    import coherence_llm

    for name in coherence_llm.__all__:
        assert name in dir(coherence_llm)
        assert getattr(coherence_llm, name) is getattr(coherence_llm, name)
    assert coherence_llm.memory.MonoidFoldLayer is MonoidFoldLayer
    assert coherence_llm.PortableVault is PortableVault
    with pytest.raises(AttributeError):
        getattr(coherence_llm, "missing_api")
