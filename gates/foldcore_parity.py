"""Offline differential against the pinned, read-only archive and actual Living Mind dock.

Run with python -B -m gates.foldcore_parity. Set COHERENCE_COMPRESSION_ROOT and
LIVING_MIND_ROOT to override sibling discovery. Writes only JSON to stdout.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from coherence_llm import foldcore_archive as active

ROOT = Path(__file__).resolve().parents[1]
COMPRESSION = "34386168c273a2083072fbe02b10c837df2c91e5"
MIND = "5ad3ed6c3dd40d20d7fbecb7eae57552947fe31d"
MODES = ("centered_only", "coherence_capital", "coherence_capital_nematic",
         "causal_sherman_morrison", "mean_pool", "random")


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def oracle(name, pin, subdir):
    key = name.upper().replace("-", "_") + "_ROOT"
    root = Path(os.environ.get(key, ROOT.parent / name)).resolve()
    git = ["git", "--no-optional-locks", "-C", str(root)]
    check(subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == pin, name)
    subprocess.run(git + ["diff", "--exit-code", "--quiet", pin, "--", subdir], check=True)
    os.environ[key] = str(root)
    sys.path.insert(0, str(root))
    return root


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exercise(api, dock, mode):
    cfg = api.FoldCoreArchiveConfig(dim=8, seed=42, radar_mode=mode,
                                    sketch_rank=2 if mode == "coherence_capital_nematic" else 0)
    a = api.FoldCoreArchive(cfg)
    # Reuse the pinned dock's digest method, including RNG, dirty caches and counters.
    def state():
        return dock.UnifiedFoldCoreDock.archive_full_state_digest(holder)

    holder = SimpleNamespace(archive=a)
    rng = np.random.default_rng(145)
    basis = np.eye(cfg.dim)
    turn = basis.copy()
    turn[:2] = basis[[1, 0]]
    turn[0] *= -1
    for i in range(5):
        a.fold_episode_page(basis[[i]] + rng.normal(size=(4, 8)) / 10, rng.normal(size=(4, 8)),
                            gauge_fold_op=turn, content_frame_pos=i)
    hits = [[d.page_id for d in a.radar_select_pages(q, top_k=3)] for q in basis[:3]]
    _, blob = a.export_portable_vault(basis)
    check(blob.startswith(b"PLTVLT01"), "magic")
    a.unfold_pages_exact([1])
    for invalid in (lambda: a.refold_pages([1, 1]), lambda: a.unfold_pages_exact([1, 999]),
                    lambda: a.import_portable_vault(blob, basis)):
        reject_unchanged(invalid, state)
    a.refold_pages([1])
    reject_unchanged(lambda: a.import_portable_vault(blob[:-1] + bytes([blob[-1] ^ 1]), basis), state)
    reject_unchanged(lambda: a.import_portable_vault(blob, np.zeros_like(basis)), state)
    a.import_portable_vault(blob, basis[::-1])
    k, v = a.unfold_pages_exact([4, 1, 4])
    a.refold_pages([4, 1, 4])
    timed = api.FoldCoreArchive(replace(cfg, time_cell_dim=4))
    timed.fold_episode_page(k, v, content_frame_pos=65536)
    rebased, _ = timed.unfold_pages_exact([0], target_frame_pos=177)
    timed.refold_pages([0])
    return dict(vault=sha(blob), radar=hits, state=state(), rows=sha(k.tobytes() + v.tobytes()),
                rebase=sha(rebased.tobytes()), atomic_failures=5)


def reject_unchanged(call, state):
    initial = state()
    try:
        call()
    except ValueError:
        check(state() == initial, "failed transaction mutated archive")
    else:
        raise AssertionError("bad input accepted")


def readonly(api, dock, mode):
    eye = np.eye(64)
    d = dock.UnifiedFoldCoreDock(dock.UnifiedSpineConfig(dim=64, foldcore_radar_mode=mode), eye[-1])
    # Supply a new instance to this one test object. No changes to either dependency's imports.
    d.archive_cfg = api.FoldCoreArchiveConfig(**vars(d.archive_cfg))
    d.archive = api.FoldCoreArchive(d.archive_cfg)
    d.archive.begin_eviction_barrier()
    for q in eye[:6]:
        d.fold_episode(k_topic=q, v_topic=q, v_seq=eye[:3], phi_seq=eye[6:9], polarity_scalar=1.)
    states = []
    for dirty in (True, False):
        initial = d.archive_full_state_digest()
        check(d.archive._index_dirty == dirty, "unexpected index state")
        candidates = d.unfold_candidates_via_c0_radar(eye[0], read_only=True)
        check(bool(candidates), "read-only probe did not unfold")
        raw = d.export_raw_vault_bytes()
        check(initial == d.archive_full_state_digest(), "read-only drift")
        states.append([initial, sha(raw), len(candidates)])
        if dirty:
            d.archive.end_eviction_barrier()
    return states


def main():
    sys.dont_write_bytecode = True
    cc = oracle("coherence-compression", COMPRESSION, "clr_runtime/foldcore_archive")
    lm = oracle("living-mind", MIND, "living_mind")
    import living_mind.archive_dock as dock
    import clr_runtime.foldcore_archive as old
    check(Path(dock.__file__).resolve().is_relative_to(lm), "wrong dock")
    check(Path(old.__file__).resolve().is_relative_to(cc), "wrong archive")
    result = dict(compression=COMPRESSION, living_mind=MIND, numpy=np.__version__,
                  tier="PRELIMINARY / EXPLORATORY", modes={}, read_only={}, receipts={})
    for probe, modes, section in ((exercise, MODES, "modes"),
                                  (readonly, dock.SUPPORTED_RADAR_MODES, "read_only")):
        for mode in modes:
            expected = probe(old, dock, mode)
            actual = probe(active, dock, mode)
            check(actual == expected, f"{section} mismatch in {mode}: {actual} vs {expected}")
            result[section][mode] = actual
    for receipt in sorted((ROOT / "results").glob("exp33*.json")):
        original = subprocess.check_output(["git", "-C", str(cc), "show", f"{COMPRESSION}:results/{receipt.name}"])
        check(receipt.read_bytes() == original, receipt.name)
        result["receipts"][receipt.name] = sha(original)
    check(len(result["receipts"]) == 4, "missing frozen receipt")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
