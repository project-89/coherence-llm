"""Deterministic C0 probe with the Living Mind dock's page-count-keyed noise."""
import numpy as np
import pytest

from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig


def probe(ref, overlap):
    a = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, familiarity_energy_floor=.12,
                                             c0_singleton_reference_drive=ref))
    eye = np.eye(4)
    a.fold_episode_page(eye[:1], eye[:1])
    cue = overlap * eye[0] + np.sqrt(1. - overlap**2) * eye[1]
    a._w_radar = np.zeros(0, dtype=np.complex128)
    result = a.radar_select_pages(cue, rng_use=np.random.default_rng([0, 3305, 1]))
    return a, [p.page_id for p in result]


def test_reference_is_opt_in_and_never_a_candidate():
    for x in (1., .5):
        baseline, old = probe(None, x)
        ref, new = probe(.5, x)
        assert old == [] and new == [0]
        assert baseline.last_radar_raw_energy_peak == ref.last_radar_raw_energy_peak
        assert ref._w_radar.shape == (1,) and ref.single_lit_radar_waves == 1
    assert probe(1., 1.)[1] == []  # equal-drive sham
    for x in (0., -1.):
        ref, ids = probe(.5, x)
        assert not ids and ref.familiarity_abstentions == 1 and ref.total_c0_radar_waves == 0
    # Limitation: even a weak, just-admitted overlap can fire.
    assert probe(.5, .15)[1] == [0]
    for x in (-.1, 1.01, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            FoldCoreArchive(FoldCoreArchiveConfig(c0_singleton_reference_drive=x))


def test_one_remaining_active_page_reference_is_transient():
    arch = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, c0_singleton_reference_drive=.5))
    mask = np.array([False, True, False])
    power, lit = arch._run_c0_radar_wave(np.array([1., 1., 1.]), mask, arch.rng)
    assert power.shape == arch._w_radar.shape == (3,)
    np.testing.assert_array_equal(lit, mask)
