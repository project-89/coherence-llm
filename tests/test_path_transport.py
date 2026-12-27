"""Numerical checks of Core's PathArchive, PathLift and PathMemory conventions."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from coherence_llm.foldcore_archive import (
    AffineGaugePacket, FoldCoreArchive, FoldCoreArchiveConfig, PathBoundary,
    PathManifest, PathSpan, decode_portable_vault_bytes, fold_packets,
    relative_loop, spherical_transport, spherical_turn,
)


def check_same(p, q):
    np.testing.assert_allclose(p.R, q.R, atol=1e-13)
    np.testing.assert_allclose(p.z, q.z, atol=1e-13)


def test_replay_pages_local_charts_and_relative_loop():
    rng = np.random.default_rng(3306)
    frames = [np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(5)]
    frames[2][:, 0] *= -1
    steps = [AffineGaugePacket.from_pre_injection(r, x) for r, x in
             zip(frames[:4], rng.normal(size=(4, 6)))]
    h = rng.normal(size=6)
    expected = h
    for p in steps:
        expected = p.apply(expected)
    whole = fold_packets(steps, 6)
    np.testing.assert_allclose(whole.apply(h), expected, atol=1e-13)
    np.testing.assert_allclose(fold_packets([], 6).apply(h), h)
    for i in range(5):
        check_same(fold_packets(steps[i:], 6).after(fold_packets(steps[:i], 6)), whole)
    local = [s.localize(a, b) for s, a, b in zip(steps, frames, frames[1:])]
    x, y = frames[0], frames[-1]
    check_same(fold_packets(local, 6), whole.localize(x, y))
    np.testing.assert_allclose(whole.localize(x, y).apply(x @ h), y @ expected, atol=1e-13)
    q = fold_packets(reversed(steps), 6)
    loop = relative_loop(whole, q)
    np.testing.assert_allclose(loop, q.R.T @ whole.R)
    np.testing.assert_allclose(relative_loop(whole.localize(x, y), q.localize(x, y)),
                               x @ loop @ x.T, atol=1e-13)


def test_path_memory_equal_lag_and_trace_distinct_action():
    a, b, c, d = np.eye(4)
    left = np.array([a, b, c, a, b, d, a])
    right = np.array([a, b, d, a, b, c, a])
    p, q = spherical_transport(left), spherical_transport(right)
    np.testing.assert_array_equal(left[:-1].T @ left[1:], right[:-1].T @ right[1:])
    np.testing.assert_equal(np.trace(p.R), np.trace(q.R))
    np.testing.assert_array_equal(p.apply(b), c)
    np.testing.assert_array_equal(q.apply(b), d)
    check_same(spherical_transport(left[3:]).after(spherical_transport(left[:4])), p)
    reflect = np.diag([-1., 1., 1., 1.])
    check_same(spherical_transport(left @ reflect.T), p.rebase(reflect))
    np.testing.assert_array_equal(spherical_turn(a, a), np.eye(4))
    np.testing.assert_array_equal(spherical_turn(a, b) @ d, d)
    for bad in (-a, -a + 1e-8*b, a*2, np.zeros(4), [np.nan]*4, np.ones(3)):
        with pytest.raises(ValueError):
            spherical_turn(a, bad)
    with pytest.raises(ValueError):
        spherical_transport([a, np.zeros(4), b])


def test_packet_ownership_shape_and_orthogonality():
    r = np.eye(4)
    x = np.arange(4.)
    r[:2] = r[[1, 0]]
    p = AffineGaugePacket.from_pre_injection(r, x)
    np.testing.assert_array_equal(p.apply(2*x), r @ (3*x))
    r[:] = 0
    x[:] = 0
    np.testing.assert_array_equal(p.z, [1., 0., 2., 3.])
    with pytest.raises(ValueError):
        p.R.setflags(write=True)
    for bad in (r, np.ones((4, 2)), np.eye(4)*1j, np.eye(4)*2):
        with pytest.raises(ValueError):
            AffineGaugePacket(bad, x)
        with pytest.raises(ValueError):
            p.localize(bad, np.eye(4))
    for bad in (None, np.zeros((4, 1)), [np.inf]*4):
        with pytest.raises(ValueError):
            AffineGaugePacket(np.eye(4), bad)
    with pytest.raises(ValueError):
        fold_packets([p, None], 4)


def archive_with_pages():
    a, b, c, d = np.eye(4)
    archive = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, radar_mode="coherence_capital_nematic",
                                                    sketch_rank=2, use_polar_lift_sketch=True))
    pages = []
    for start, end, x in ((a, b, d), (b, c, b)):
        rows = np.array([start, end])
        packet = AffineGaugePacket.from_pre_injection(spherical_turn(start, end), x)
        desc = archive.fold_episode_page(rows, rows, gauge_fold_op=packet.R, gauge_fold_offset=packet.z)
        pages.append(desc)
    return archive, pages


@pytest.mark.parametrize("reflection", [False, True])
def test_mixed_vault_rigid_transfer_unknown_legacy_and_explicit_zero(reflection):
    src, pages = archive_with_pages()
    eye = np.eye(4)
    legacy = src.fold_episode_page(eye, eye)
    zero = src.fold_episode_page(eye, eye, gauge_fold_op=eye, gauge_fold_offset=np.zeros(4))
    assert legacy.gauge_fold_offset is None and legacy.folded_state_sha256 != zero.folded_state_sha256
    assert src.memory_byte_accounting()["cold_gauge_ops_bytes"] == 8 * (4*4*4 + 3*4)
    _, blob = src.export_portable_vault(eye)
    assert blob[:8] == b"PLTVLT01"
    decoded = decode_portable_vault_bytes(blob)
    assert decoded["pages"][2]["gauge_fold_offset"] is None
    np.testing.assert_array_equal(decoded["pages"][3]["gauge_fold_offset"], np.zeros(4))
    dst = FoldCoreArchive(src.cfg)
    Q = spherical_turn(eye[1], eye[3])
    if reflection:
        Q[0] *= -1
    dst.import_portable_vault(blob, eye @ Q.T)
    p = src.compose_page_packets([0, 1])
    check_same(dst.compose_page_packets([0, 1]), p.rebase(Q))
    for page in pages:
        got = dst.get_page_descriptor(page.page_id)
        np.testing.assert_allclose(got.gauge_fold_op, Q @ page.gauge_fold_op @ Q.T, atol=1e-13)
        np.testing.assert_allclose(got.gauge_fold_offset, Q @ page.gauge_fold_offset, atol=1e-13)
        with pytest.raises(ValueError):
            got.gauge_fold_offset[0] = 123
    assert dst.get_page_descriptor(2).gauge_fold_offset is None
    for ids in ([], [0, 2], [1, 99], [False]):
        with pytest.raises(ValueError):
            dst.compose_page_packets(ids)


def test_offset_integrity_and_atomicity():
    src, _ = archive_with_pages()
    eye = np.eye(4)
    z = np.arange(11., 15.)
    src.fold_episode_page(eye, eye, gauge_fold_op=eye, gauge_fold_offset=z)
    _, raw = src.export_portable_vault(eye)
    start = raw.index(z.astype("<f8").tobytes())
    altered = bytearray(raw)
    altered[start] ^= 1
    z[:] = 0
    np.testing.assert_array_equal(src.get_page_descriptor(2).gauge_fold_offset, np.arange(11., 15.))
    for bad in (altered, altered[:-32] + sha256(altered[:-32]).digest()):
        with pytest.raises(ValueError, match="SHA-256"):
            src.import_portable_vault(bad, eye)
        assert raw == src.export_portable_vault(eye)[1]
    for off in ([np.nan]*4, np.zeros(3), np.zeros((1, 4)), np.ones(4)*1j):
        with pytest.raises(ValueError):
            src.fold_episode_page(eye, eye, gauge_fold_op=eye, gauge_fold_offset=off)
    for op in (None, np.diag([-1., 1., 1., 1.])):
        with pytest.raises(ValueError):
            src.fold_episode_page(eye, eye, gauge_fold_op=op, gauge_fold_offset=z)
    assert raw == src.export_portable_vault(eye)[1]
    src._pages[2].gauge_fold_offset[0] += 1.
    with pytest.raises(ValueError):
        src.unfold_pages_exact([0, 2])
    assert not src._active_unfolded_ids
    with pytest.raises(ValueError):
        src.compose_page_packets([0, 2])


def test_manifest_requires_full_extent_exact_adjacency_and_live_digest():
    archive, pages = archive_with_pages()
    a, b, c = [PathBoundary("s", 7, i, i/4, "frame", f"obs-{i}") for i in range(3)]
    p = PathSpan(0, a, b, 1, 1., pages[0].folded_state_sha256)
    q = PathSpan(1, b, c, 1, .5, pages[1].folded_state_sha256)
    path = PathManifest(a, c, (0, 1), (p, q))
    check_same(archive.certify_path(path), archive.compose_page_packets([0, 1]))
    assert path.elapsed_time == .5
    for bad in (dict(start=np.array([a], dtype=object)), dict(end=np.array([c], dtype=object))):
        with pytest.raises(ValueError, match="typed path endpoints"):
            replace(path, **bad)
    assert archive.total_unfold_calls == archive.total_refold_calls == 0
    for change in (dict(frame="f"), dict(observation_id="o"), dict(clock=.3)):
        with pytest.raises(ValueError):
            replace(path, spans=(p, replace(q, start=replace(b, **change))))
    for change in (dict(stream_id="other"), dict(revision=6), dict(position=0), dict(clock=.6)):
        with pytest.raises(ValueError):
            replace(q, start=replace(b, **change))
    for bad in (dict(ordered_ids=(1, 0)), dict(ordered_ids=(0, 0)), dict(spans=(p,)),
                dict(ordered_ids=(0,), spans=(p,)), dict(ordered_ids=(1,), spans=(q,))):
        with pytest.raises(ValueError):
            replace(path, **bad)
    for bad in (dict(accepted_steps=0), dict(support=0), dict(support=np.nan), dict(payload_sha256="")):
        with pytest.raises(ValueError):
            replace(q, **bad)
    changed = replace(path, spans=(p, replace(q, payload_sha256="0"*64)))
    assert changed.sha256 != path.sha256
    with pytest.raises(ValueError):
        archive.certify_path(changed)
    long_end = replace(c, position=4)
    with pytest.raises(ValueError):
        archive.certify_path(replace(path, end=long_end, spans=(p, replace(q, end=long_end, accepted_steps=3))))
    # A valid replacement at the same IDs still invalidates old content.
    eye = np.eye(4)
    archive.import_portable_vault(archive.export_portable_vault(eye)[1], eye[::-1])
    with pytest.raises(ValueError, match="stale"):
        archive.certify_path(path)


def test_failed_index_rebuild_does_not_publish_or_advance_rng(monkeypatch):
    a, _ = archive_with_pages()
    eye = np.eye(4)
    raw = a.export_portable_vault(eye)[1]
    rng = a.rng.bit_generator.state

    def fail(_):
        raise np.linalg.LinAlgError("injected rebuild failure")

    monkeypatch.setattr(np.linalg, "eigh", fail)
    with pytest.raises(np.linalg.LinAlgError):
        a.import_portable_vault(raw, eye[::-1])
    assert a.rng.bit_generator.state == rng
    assert a.export_portable_vault(eye)[1] == raw
