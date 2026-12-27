"""The locked raw results replay without a runtime dependency on the Track A peer."""
import json
from pathlib import Path

import pytest

from gates.organism_preservation import sha, verify_receipts


def load_split(split):
    path = Path(__file__).resolve().parents[1] / "results" / f"organism_preservation_{split}.json"
    raw = path.read_bytes()
    if sha(raw) != path.with_suffix(".json.sha256").read_text().split()[0]:
        raise ValueError("receipt digest mismatch")
    return json.loads(raw)


def test_locked_organism_summary_and_disjoint_histories():
    pilot, main = load_split("pilot"), load_split("main")
    verify_receipts([pilot, main])
    for data in (pilot, main):
        assert not data["bundle"]["dirty"]
        assert data["bundle"]["head"] == "9a14f034438028e2e1762d5259c5088176e4fc7a"
    assert pilot["bundle"]["inputs"] == main["bundle"]["inputs"]
    summary = main["summary"]
    assert summary["worlds"] == 20 and summary["trials"] == 80
    arms = summary["arms"]
    for arm in arms.values():
        assert arm["max_transport"] <= 1e-14
    for name in ("full", "bonds", "live", "live8"):
        assert arms[name]["max_coord"] <= 1e-14 and arms[name]["max_delta"] <= 1e-14
        assert arms[name]["retrieval_agreement"] == summary["trials"]
    live = arms["live"]
    assert live["max_A"] == live["max_K"] == 0
    assert live["min_dA"] > 0 and live["min_dK"] > 0
    assert all(error <= 1e-14 for name, error in live.items() if name.startswith("max_next_"))
    assert live["chiral_agreement"] == live["continued_agreement"] == summary["trials"]


def test_receipt_verifier_catches_split_reuse_and_score_drift():
    pilot, main = load_split("pilot"), load_split("main")
    visit = main["worlds"][0]["trials"]["v0"]
    original = visit["query"]
    visit["query"] = pilot["worlds"][0]["trials"]["v1"]["write"]
    with pytest.raises(ValueError, match="cross-split overlap"):
        verify_receipts([pilot, main])
    visit["query"] = original
    visit["direct"]["scores"] = dict.fromkeys(visit["direct"]["scores"], 0.0)
    with pytest.raises(ValueError, match="decision inconsistent"):
        verify_receipts([main])
