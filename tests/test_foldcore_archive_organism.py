"""Track B checkpoints exercise real PLTVLT01 replacement and merge."""
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pytest

from coherence_llm.foldcore_archive import (
    AffineGaugePacket, FoldCoreArchive, FoldCoreArchiveConfig, OrganismEncoding,
    OrganismFrame, OrganismSnapshot, decode_portable_vault_bytes, fit_rigid_packet,
    fold_packets,
)


D, N = 6, 19
EYE = np.eye(D)


def archive(d=D):
    return FoldCoreArchive(FoldCoreArchiveConfig(dim=d, radar_mode="mean_pool"))


def haar(rng, parity=-1):
    q, r = np.linalg.qr(rng.normal(size=(D, D)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) * parity < 0:
        q[:, 0] *= -1
    return q


def fixture():
    rng = np.random.default_rng(971942)
    birth = rng.normal(size=(N, D))
    birth /= np.linalg.norm(birth, axis=1, keepdims=True)
    frame = OrganismFrame("source", tuple(f"site-{i}" for i in range(N)), birth, haar(rng, 1))
    history = [AffineGaugePacket(haar(rng, 1), rng.normal(size=D) / 10) for _ in range(3)]
    packet = fold_packets(history, D)
    delta = rng.normal(size=(N, D)) * .02
    u = np.triu(rng.uniform(size=(N, N)), k=1)
    return OrganismSnapshot(frame, packet, 17.5, delta, u + u.T, u - u.T), haar(rng)


def test_wave36_offset_bytes_and_legacy_replacement():
    x = np.eye(4)
    a = archive(4)
    a.fold_episode_page(x, -x, gauge_fold_op=-x, gauge_fold_offset=x[2])
    raw = a.export_portable_vault(x)[1]
    # Generated independently from the unmodified 695f600b57 archive.
    assert sha256(raw).hexdigest() == "00996c6fcb7a2ddd904bc123cfcb8ae38446b023246ba783e7654414958dee65"
    assert "organism_payload" not in decode_portable_vault_bytes(raw)
    a.write_organism("v", OrganismSnapshot(OrganismFrame("f", tuple("abcd"), x, x),
                                            AffineGaugePacket(x, x[0]), 0))
    a.import_portable_vault(raw, x)
    assert a.organism_ids == ()
    # The existing KV importer recomputes the folded hash even on an identity fit.
    assert sha256(a.export_portable_vault(x)[1]).hexdigest() == "65c8c44c7530b45ca71c83824949709b4f7d8d1b04a8c8611a9946134ef48b82"


def test_reflected_merge_and_mixed_vault():
    s, q = fixture()
    axes = s.frame.calibration_axes
    target = axes @ q.T
    first, second, receiver = archive(), archive(), archive()
    first.write_organism("one", s)
    second.write_organism("two", replace(s, physical_time=18.0))
    first.fold_episode_page(s.frame.Z_birth, s.coordinates(), gauge_fold_op=s.packet.R,
                            gauge_fold_offset=s.packet.z)
    raw = first.export_portable_vault(axes)[1]
    receiver.import_portable_vault(raw, target, reference_frame="target")
    receiver.merge_organism_vault(second.export_portable_vault(axes)[1], target, reference_frame="target")
    assert receiver.organism_ids == ("one", "two") and receiver.n_retained_pages == 1
    np.testing.assert_allclose(receiver._pages[0].values, s.coordinates() @ q.T, atol=1e-14, rtol=0)
    saved = receiver.export_portable_vault(target)[1]
    fresh = archive()
    fresh.import_portable_vault(saved, target)
    before = fresh.export_portable_vault(target)[1]
    rng = fresh.rng.bit_generator.state
    for key, time in (("one", 17.5), ("two", 18.0)):
        out = fresh.wake_organism(key)
        assert out.physical_time == time and out.frame.reference_frame == "target"
        assert out.frame.anchor_ids == s.frame.anchor_ids and not out.approximate
        for actual, expected in ((out.packet.R, q @ s.packet.R @ q.T),
                                 (out.packet.z, q @ s.packet.z),
                                 (out.frame.Z_birth, s.frame.Z_birth @ q.T),
                                 (out.delta_Z, s.delta_Z @ q.T),
                                 (out.coordinates(), s.coordinates() @ q.T)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        for matrix, source in ((out.K, s.K), (out.A, s.A)):
            np.testing.assert_array_equal(matrix, source)
            with pytest.raises(ValueError):
                matrix.setflags(write=True)
    assert fresh.rng.bit_generator.state == rng
    assert receiver.memory_byte_accounting()["organism_bank_bytes"] == len(
        decode_portable_vault_bytes(saved)["organism_payload"])
    assert fresh.export_portable_vault(target)[1] == before


@pytest.mark.parametrize("mode,rank", [("low_rank", 2), ("int8", None), ("none", None), ("full", None)])
def test_compression_and_chart_changes_do_not_requantize(mode, rank):
    s, q = fixture()
    a, b = archive(), archive()
    axes = s.frame.calibration_axes
    a.write_organism("test", s, encoding=OrganismEncoding(residual=mode, rank=rank, bonds="int8"))
    raw = a.export_portable_vault(axes)[1]
    original = a.wake_organism("test")
    b.import_portable_vault(raw, axes @ q.T)
    back = b.export_portable_vault(axes @ q.T)[1]
    assert decode_portable_vault_bytes(raw)["organism_payload"] == decode_portable_vault_bytes(back)["organism_payload"]
    out = b.wake_organism("test")
    np.testing.assert_allclose(out.coordinates(), original.coordinates() @ q.T, atol=1e-14, rtol=0)
    assert out.approximate and (out.delta_Z is None) == (mode == "none")
    if rank:
        assert np.linalg.matrix_rank(out.delta_Z) == rank
    if mode == "int8":
        assert np.max(np.abs(original.delta_Z - s.delta_Z)) < 0.001
    for mat, src, sign in ((out.K, s.K, 1), (out.A, s.A, -1)):
        np.testing.assert_array_equal(mat, mat.T * sign)
        np.testing.assert_allclose(mat, src, rtol=0, atol=1/254)


def test_sparse_independent_bonds_and_rigid_fit():
    s, _ = fixture()
    a = archive()
    k = np.diag(np.arange(N, dtype=float))
    for key, data in (("only_K", replace(s, K=k, A=None)), ("only_A", replace(s, K=None))):
        a.write_organism(key, data, encoding=OrganismEncoding(bonds="sparse"))
    assert a.wake_organism("only_K").A is None and a.wake_organism("only_A").K is None
    np.testing.assert_array_equal(a.wake_organism("only_K").K, k)
    np.testing.assert_array_equal(a.wake_organism("only_A").A, s.A)
    rigid = replace(s, delta_Z=None)
    fitted = fit_rigid_packet(s.frame.Z_birth, rigid.coordinates())
    np.testing.assert_allclose(fitted.R, s.packet.R, atol=1e-14, rtol=0)
    np.testing.assert_allclose(fitted.z, s.packet.z, atol=1e-14, rtol=0)


def test_atomic_rejection_and_read_only():
    s, q = fixture()
    axes = s.frame.calibration_axes
    a = archive()
    a.write_organism("old", s)
    a.fold_episode_page(EYE, EYE)
    raw = a.export_portable_vault(axes)[1]
    before = a.rng.bit_generator.state
    bad = bytearray(raw)
    bad[-33] ^= 1
    other = archive()
    other.write_organism("new", replace(s, frame=replace(s.frame, anchor_ids=s.frame.anchor_ids[::-1])))
    mismatch = other.export_portable_vault(axes)[1]
    for action in (
        lambda: a.import_portable_vault(bytes(bad), axes),
        lambda: a.import_portable_vault(raw, axes @ q.T, proper_rotation_only=True, max_anchor_rel_err=None),
        lambda: a.import_portable_vault(raw, axes * 1.01),
        lambda: a.merge_organism_vault(mismatch, axes),
        lambda: a.merge_organism_vault(raw, axes),
        lambda: a.export_portable_vault(axes @ q.T),
        lambda: a.write_organism("old", s),
        lambda: a.write_organism("invalid", s, encoding=OrganismEncoding(residual="low_rank", rank=D+1)),
        lambda: a.write_organism("new", replace(s, frame=replace(s.frame, Z_birth=-s.frame.Z_birth))),
        lambda: a.wake_organism("missing"),
    ):
        with pytest.raises(ValueError):
            action()
        assert a.export_portable_vault(axes)[1] == raw and before == a.rng.bit_generator.state
    a.begin_eviction_barrier()
    with pytest.raises(ValueError):
        a.write_organism("new", s)
    a.end_eviction_barrier()
    for changes in (dict(A=s.K), dict(K=s.A), dict(physical_time=float("inf")),
                    dict(delta_Z=np.zeros((D, N)))):
        with pytest.raises(ValueError):
            replace(s, **changes)


@dataclass
class Config:
    living_a: bool = True


class Sensor:
    def __init__(self, z, k, config):
        self.Z, self.K, self.config = z, k, config


def test_sensor_checkpoint_is_independent_and_lossy_wake_explicit():
    s, q = fixture()
    parent = Sensor(s.coordinates(), s.K.copy(), Config())
    parent.A, parent.P_hist = s.A.copy(), np.diag(np.arange(1., D+1))
    parent.f_site, parent.s_site = np.arange(N), -np.arange(N)
    parent.eps_anc, parent.sim_time = 0.01, 56.25
    parent.ticks, parent.total_step_caps, parent.total_info_gain = 1024, 47, 3.45
    checkpoint = OrganismSnapshot.capture(s.frame, parent, s.packet)
    parent.K[:] = 0
    a = archive()
    for name, mode in (("exact", "full"), ("lossy", "int8"), ("geometry", "none")):
        a.write_organism(name, checkpoint, encoding=OrganismEncoding(bonds=mode))
    axes = s.frame.calibration_axes
    a.import_portable_vault(a.export_portable_vault(axes)[1], axes @ q.T)
    geometry = a.wake_organism("geometry")
    assert geometry.approximate and geometry.K is None and geometry.A is None
    with pytest.raises(ValueError):
        geometry.wake_sensor(Sensor, Config, allow_lossy=True)
    with pytest.raises(ValueError):
        a.wake_organism("lossy").wake_sensor(Sensor, Config)
    a.wake_organism("lossy").wake_sensor(Sensor, Config, allow_lossy=True)
    live = a.wake_organism("exact").wake_sensor(Sensor, Config)
    for field in ("config", "ticks", "sim_time", "total_step_caps", "eps_anc", "total_info_gain"):
        assert getattr(live, field) == getattr(parent, field)
    np.testing.assert_allclose(live.P_hist, q @ parent.P_hist @ q.T, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(live.K, s.K)
    np.testing.assert_array_equal(live.f_site, parent.f_site)
    live.A[:] = 0
    np.testing.assert_array_equal(a.wake_organism("exact").A, s.A)


def test_merge_independently_calibrated_writers_and_resave():
    s, q = fixture()
    other_chart = haar(np.random.default_rng(94534))
    s2 = s.rebase(other_chart, "second")
    a, b, receiver = archive(), archive(), archive()
    a.write_organism("a", s)
    b.write_organism("b", s2)
    local = s.frame.calibration_axes @ q.T
    for writer, frame in ((a, s.frame), (b, s2.frame)):
        raw = writer.export_portable_vault(frame.calibration_axes)[1]
        receiver.merge_organism_vault(raw, local, reference_frame="new")
    reloaded = archive()
    reloaded.import_portable_vault(receiver.export_portable_vault(local)[1], local)
    for key in ("a", "b"):
        actual = reloaded.wake_organism(key)
        np.testing.assert_allclose(actual.coordinates(), s.coordinates() @ q.T, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(actual.A, s.A)
        np.testing.assert_array_equal(actual.K, s.K)


def test_low_rank_is_still_approximate_after_full_reencoding():
    s, _ = fixture()
    vault, copy = archive(), archive()
    vault.write_organism("v", s, encoding=OrganismEncoding(residual="low_rank", rank=1))
    copy.write_organism("copy", vault.wake_organism("v"))
    assert copy.wake_organism("copy").approximate
