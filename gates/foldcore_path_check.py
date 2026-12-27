"""Exploratory public-dock replay of the Core singleton protocol, plus a weak cue.

Use the same read-only sibling configuration as gates.foldcore_parity.
"""
from dataclasses import replace
import json
import sys

import numpy as np

from coherence_llm.foldcore_archive import (
    FoldCoreArchive, FoldCoreArchiveConfig, spherical_transport,
)
from gates.foldcore_parity import COMPRESSION, MIND, check, oracle


def study(dock, seed, reverse):
    basis = np.linalg.qr(np.random.default_rng(seed).normal(size=(64, 64)))[0].T
    a, b, c, d, x, pol = basis[:6]
    early, late = (d, c) if reverse else (c, d)
    rows = np.array([a, b, early, a, b, late, a])
    cues = {"exact": a, "partial": .5*a + np.sqrt(.75)*x, "orthogonal": x,
            "opposite": -a, "weak": .15*a + np.sqrt(1 - .15**2)*x}
    results = {}
    for label, ref in (("legacy", None), ("reference", .5)):
        reader = dock.UnifiedFoldCoreDock(dock.UnifiedSpineConfig(dim=64), pol)
        cfg = FoldCoreArchiveConfig(**vars(reader.archive_cfg))
        reader.archive_cfg = replace(cfg, c0_singleton_reference_drive=ref)
        reader.archive = FoldCoreArchive(reader.archive_cfg)
        reader.fold_episode(k_topic=a, v_topic=a, v_seq=rows, phi_seq=basis[6:13],
                            polarity_scalar=1., v_next=a)
        for name, cue in cues.items():
            arch = reader.archive
            prior = arch.total_c0_radar_waves
            hits = reader.unfold_candidates_via_c0_radar(cue, top_k=1)
            admitted = arch.total_c0_radar_waves > prior
            record = results.setdefault(name, {"familiar": admitted})
            check(record["familiar"] == admitted, "familiarity changed")
            record[label] = bool(hits)
            if hits:
                v = spherical_transport(hits[0]["v_seq"]).apply(b)
                check(float(v @ (early - late)) > .001, "wrong loop order")
    return dict(seed=seed, order="dc" if reverse else "cd", cues=results)


def main():
    sys.dont_write_bytecode = True
    oracle("coherence-compression", COMPRESSION, "clr_runtime/foldcore_archive")
    oracle("living-mind", MIND, "living_mind")
    import living_mind.archive_dock as dock
    rows = [study(dock, seed, reverse) for seed in range(45000, 45024) for reverse in (False, True)]
    counts = {cue: {k: sum(row["cues"][cue][k] for row in rows) for k in values}
              for cue, values in rows[0]["cues"].items()}
    print(json.dumps(dict(tier="PRELIMINARY / EXPLORATORY", living_mind=MIND,
                          core_reference="4072ca68fed609c3ad631275e463f06c660c6fc1",
                          numpy=np.__version__, counts=counts, trials=rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
