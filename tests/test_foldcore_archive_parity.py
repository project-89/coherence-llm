"""Portable, exact fixtures from coherence-compression 34386168c2 without sibling dependencies."""
import hashlib
import json
from pathlib import Path

import numpy as np

from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig


def test_frozen_legacy_bytes_and_selection():
    archive = FoldCoreArchive(FoldCoreArchiveConfig(dim=4, radar_mode="mean_pool"))
    for v in np.eye(4):
        archive.fold_episode_page(np.array([v]), np.array([-v]), content_frame_pos=17)
    _, raw = archive.export_portable_vault(np.eye(4))
    if hashlib.sha256(raw).hexdigest() != "5ca5cdc453ecbe1009efdd113ee1bc389b3ab7b44aa986b21c6d6c127d7bfe61":
        raise AssertionError("legacy PLTVLT01 bytes changed")
    if [p.page_id for p in archive.radar_select_pages(np.eye(4)[1])] != [1]:
        raise AssertionError("legacy radar changed")


def test_mirrored_receipts():
    results = Path(__file__).resolve().parents[1] / "results"
    reference = json.loads((results / "foldcore_parity.json").read_text())
    if len(reference["receipts"]) != 4:
        raise AssertionError("missing historical receipts")
    for name, expected in reference["receipts"].items():
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(name)


def test_empty_vault_preserves_dormant_sm_buffers():
    cfg = FoldCoreArchiveConfig(dim=4, radar_mode="causal_sherman_morrison")
    a = FoldCoreArchive(cfg)
    eye = np.eye(4)
    raw = a.export_portable_vault(eye)[1]
    for row in eye[:2]:
        a.fold_episode_page(row[None], row[None])
    mc, norms = a._sm_Mc.copy(), a._sm_m_norms.copy()
    a.import_portable_vault(raw, eye)
    assert a.n_retained_pages == 0 and a.radar_select_pages(eye[0]) == []
    np.testing.assert_array_equal(a._sm_Mc, mc)
    np.testing.assert_array_equal(a._sm_m_norms, norms)
    a.fold_episode_page(eye[:1], eye[:1])
    assert a._sm_Mc.shape == (1, 4) and a._sm_m_norms.shape == (1,)
