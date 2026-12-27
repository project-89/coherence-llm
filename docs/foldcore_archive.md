# FoldCoreArchive and ordered transport

**PRELIMINARY / EXPLORATORY** · This implementation moves Protocol 5 from
`coherence-compression` at `34386168c273a2083072fbe02b10c837df2c91e5`.
The [differential](../results/foldcore_parity.json) checks the default runtime
against that revision. The [historical EXP33 and EXP33B evidence](../CLAIM_THEOREM_MAP.yaml)
is **MEASURED (Audited)** on the original workloads. Its scope excludes the port,
the singleton option and the new transport. The archived verified pool failed
against probe-aware adversaries. Portable SHA-256 digests detect corruption.
They cannot authenticate an author.

## Column vectors and page order

**ALGEBRAIC IDENTITY** · `AffineGaugePacket(R, z)` acts by `R @ h + z`.
For the convention `R @ (h + x)`, use `AffineGaugePacket.from_pre_injection(R, x)`.
`newer.after(older)` applies the older action first. `fold_packets(packets, dim)`
takes chronological input, including the empty identity. The input and output
charts of `p.localize(Q_in, Q_out)` give `(Q_out @ R @ Q_in.T, Q_out @ z)`.
`p.rebase(Q)` changes both ends by Q. `relative_loop(p, q)` is `q.R.T @ p.R`
when the endpoints agree. A reflection is allowed as a coordinate change.
Each stored page still requires a proper rotation.

**PROVEN (Lean 4)** · Core at `4072ca68fed609c3ad631275e463f06c660c6fc1`
proves the chronological product and chart laws in `lean/PathArchive.lean`,
the two-reflection turn for non-antipodal unit vectors in `lean/PathLift.lean`
and the equal-lag, equal-trace separation in `lean/PathMemory.lean`.
`lean/PathClock.lean` gives a counterexample to recovering bond updates from
geometry and elapsed time. The numerical implementation has separate tests.
Keep receivers, support admission, dwell schedules and learning state outside
the packet. Total duration alone does not replay the learning process.

## Check coverage before using a path

**PRELIMINARY / EXPLORATORY** · The following example shares one observation
between pages. Each page accounts for two transitions. The writer must record
intended endpoints and the number of transitions actually accepted, including
any loss from row pairing or clipping. Opaque K/V alone cannot establish those
facts. The manifest is independent caller evidence. Retain its digest with
the source revision.

```python
import numpy as np
from coherence_llm.foldcore_archive import (
    FoldCoreArchive, FoldCoreArchiveConfig, PathBoundary, PathManifest,
    PathSpan, spherical_transport,
)

a = FoldCoreArchive(FoldCoreArchiveConfig(dim=4))
rows = np.eye(4)[[0, 1, 2, 3, 0]]
events = [PathBoundary("walk", 1, i, i / 4, "lab", f"event-{i}") for i in (0, 2, 4)]
spans = []
for j in range(2):
    chunk = rows[2*j:2*j+3]
    p = spherical_transport(chunk)
    d = a.fold_episode_page(chunk, chunk, gauge_fold_op=p.R, gauge_fold_offset=p.z)
    spans.append(PathSpan(d.page_id, events[j], events[j+1], len(chunk)-1, 1., d.folded_state_sha256))

path = PathManifest(events[0], events[-1], (0, 1), tuple(spans))
result = a.certify_path(path).apply(rows[1])
np.testing.assert_allclose(result, spherical_transport(rows).apply(rows[1]))
```

Keep chronological IDs independent of radar ranking. A missing page, repeated ID,
boundary mismatch, unsupported page parity, absent offset, stale digest, zero
support or clipped span raises `ValueError`. `compose_page_packets(ids)` only
computes the raw action. `compose_page_gauge_ops(ids)` retains its rotation-only
meaning. After edits or transfer into another frame, rebuild the manifest from
the new boundaries and payloads. A raw packet cannot certify its own source.

## Two storage formats

* **PRELIMINARY / EXPLORATORY** · Protocol 5 keeps `PLTVLT01` unchanged for
  `gauge_fold_offset=None`. This denotes unknown affine data. Supply an explicit
  zero vector for a known pure rotation. An affine page sets
  `has_gauge_fold_offset=true` and places D little-endian float64 values between
  the rotation and any sketch. Page and vault digests cover z. Old readers
  reject the additional bytes. The typed manifest remains external, so an
  imported page never acquires a path certificate automatically.
* **PRELIMINARY / EXPLORATORY** · In Zone 2, `MonoidFoldLayer.append_tokens`
  accepts optional `path_packets` shared across heads, one per token. A bin
  holds only the action for its own contiguous span. An edit invalidates it.
  A product outside numerical tolerance also loses its sidecar and keeps
  its K/V mass. A strict unfold excludes further unfolds until rollback,
  which restores the saved action. For other edits refold all rows
  and call `rebuild_path_packets` with every ordered evicted action and retained
  positions. `PortableVault.from_latents` and `.from_cache` accept an optional
  layer-to-packet dictionary `path_packets`. The NPZ stores separate float64
  actions and float32 banks. Only rigid, unbiased frame changes preserve them.
  NPZ packet digests are checked even with the legacy diagnostic flag
  `verify=False`. Zone 2 sidecars have no effect on attention.

## Singleton radar

**PRELIMINARY / EXPLORATORY** · The [public dock probe](../results/foldcore_path_check.json)
covers 24 frames and both loop orders with the dock's deterministic noise policy.
Default mean subtraction cancelled singleton drive and selected zero exact
and partial cues. With `c0_singleton_reference_drive=0.5`, one temporary neutral
oscillator competed when one real candidate remained. All 48 exact and 48 partial
cues fired, as did **all 48 weak cues** at cosine 0.15. The direct familiarity
gate admitted the same cases and rejected orthogonal and opposite cues.
No discrimination gain over that gate was demonstrated. The default is `None`.

## Review regressions

**PRELIMINARY / EXPLORATORY** · A cold review identified two cache accounting
failures. Composing individually valid packets could exceed the orthogonality
tolerance mid-merge. An ordinary unfold inside a strict transaction could also
lose mass on rollback. Both reproduced with real tensors. Tests in
[`test_path_llm.py`](../tests/test_path_llm.py) cover these cases, nonfinite
positions and noncanonical NPZ banks. [Path tests](../tests/test_path_transport.py)
reject untyped requested endpoints. The [empty-import regression](../tests/test_foldcore_archive_parity.py)
checks that the legacy dormant Sherman–Morrison buffers survive replacement by
an empty vault and refresh at the next write.

## Reproduction

For the two live body tests, use a sibling Foundation checkout or set
`FOUNDATION_DIR`. CI pins the required studies. The two optional differential
commands also require the original read-only compression checkout and Living
Mind at `5ad3ed6c3dd40d20d7fbecb7eae57552947fe31d`. Set
`COHERENCE_COMPRESSION_ROOT` and `LIVING_MIND_ROOT` when these are not siblings.

```sh
python3 -m pip install "numpy>=1.24" pytest
python3 -m pip install --no-deps .
export REQUIRE_FOUNDATION=1
python3 -B -m pytest tests/test_foldcore_archive*.py tests/test_path_transport.py tests/test_foldcore_zone1_purity.py
python3 -B -O -m pytest tests/test_foldcore_archive*.py tests/test_path_transport.py tests/test_foldcore_zone1_purity.py
python3 -B -m gates.foldcore_parity
python3 -B -m gates.foldcore_path_check
```

The probes emit JSON on stdout. Compare both implementations on the same
NumPy and linear algebra build. Different platforms can change the low bits
of SVD, eigensolver and floating-point results. In a full development environment
run `python3 -m pytest tests` for both zones.
