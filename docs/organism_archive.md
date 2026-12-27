# Preserving a living visit

**PRELIMINARY / EXPLORATORY.** A shared rotation and translation can move
the birth cloud, but preserve all distances between sites. A changed shape
needs additional information. FoldCore can store that deformation separately
from the clock and the bonds that determine the next live step.

## Write, move and continue

The example assumes an existing Track A sensor, its original ordered birth
cloud, and a receiver chart related by an orthogonal Q. The archive imports
only NumPy and the standard library. The caller supplies the sensor and
configuration constructors when actually resuming evolution.

```python
import numpy as np
from coherence_llm.foldcore_archive import (
    FoldCoreArchive, FoldCoreArchiveConfig, OrganismFrame, OrganismSnapshot,
    OrganismEncoding, fold_packets,
)

def transfer(sensor, birth, anchor_ids, Q, chronological_packets=None):
    d = birth.shape[1]
    axes = np.eye(d)
    frame = OrganismFrame("lab", tuple(anchor_ids), birth, axes)
    packet = None if chronological_packets is None else fold_packets(chronological_packets, d)
    state = OrganismSnapshot.capture(frame, sensor, packet)
    cfg = FoldCoreArchiveConfig(dim=d)
    source = FoldCoreArchive(cfg)
    source.write_organism("visit-1", state)
    _, blob = source.export_portable_vault(axes)

    receiver = FoldCoreArchive(cfg)
    local_axes = axes @ Q.T
    receiver.import_portable_vault(blob, local_axes, reference_frame="receiver")
    restored = receiver.wake_organism("visit-1")
    live = restored.wake_sensor(type(sensor), type(sensor.config))
    return receiver, live
```

The current adapter targets the living perturbation sensor at Track A
`b0cb065472`. Use compatible constructors and dynamics. The sensor owns
its new mutable buffers. Its normal constructor returns the reconstructed
sites to the unit sphere. Use `restored.coordinates()` for the unnormalized
reconstruction. Capturing a visit or looking it up never advances time.
The next call to `live.stream_step` advances the new organism.

For another substrate construct
`OrganismSnapshot(frame, packet, physical_time, delta_Z, K, A)` directly.
The packet is the cumulative `AffineGaugePacket(R, z)`, where `z` is b.
Each site is one row. The reconstructed cloud is
`frame.Z_birth @ packet.R.T + packet.z + delta_Z`. A missing residual
returns just the rigid projection and remains `None` on read. The supplied
site IDs must name the same rows of birth, current coordinates, traces and
both axes of the bond matrices. The caller is responsible for that alignment.
When capture receives no packet, it fits one shared proper rigid motion to
the endpoints. Its decomposition can be nonunique for deficient clouds.
It cannot recover an intermediate path or provide a coverage certificate.

## What survives

| Storage choice | Data available at wake |
|---|---|
| Default | Float64 motion and all supplied residual, bond and continuation data |
| `geometry="rotation"` or `"offset"` | Only R or b, respectively. Set `residual="none"`. Omitted b is zero or omitted R is identity for projection. |
| `residual="low_rank", rank=2` | Two float64 SVD factors, decoded into a dense approximation |
| `residual="int8"` | Signed 8-bit coefficients with one scale |
| `bonds="full"` | One triangle of each supplied symmetric K or skew A, including the K diagonal |
| `bonds="sparse"` | Exact nonzero indices and values in each triangle. Dense bonds can cost more. |
| `bonds="int8"` | A separate scale per triangle. Symmetry and skew symmetry survive quantization. |
| `bonds="none"` | Neither bond nor continuation state |

Pass these choices as `encoding=OrganismEncoding(...)` to `write_organism`.
Missing K and A remain independently absent. A live continuation also
requires the residual, precision matrix, fast and slow site traces, sensor
parameters, tick and cap counters, accumulated information gain and physical
time. A partial checkpoint cannot initialize the sensor. Lossy restarts
require `allow_lossy=True` and can follow different trajectories. The
`approximate` flag survives re-encoding a decoded approximation at full
precision. It describes codec loss, not the quality of the original data.

## Frames, merge and compatibility

The outer PLTVLT01 anchors for these vaults are the ordered D-by-D orthonormal
calibration axes. Keep their semantic order fixed. A target must supply its
own calibrated axes. With source rows S and target rows T, the map is
`Q = T.T @ S`. The bank stores the birth atlas once and keeps visits in
calibration coordinates. Under a reflection, R becomes `Q @ R @ Q.T`, b
becomes `Q @ b`, and each residual row is multiplied by `Q.T`. Precision
transforms by conjugation. Site-indexed K, A and both trace vectors keep
their values, including the sign of A. A change of ambient parity does
not reverse time. Axis semantics require external calibration.

Use `receiver.merge_organism_vault(other_blob, local_axes, reference_frame="receiver")`
to append disjoint visits without changing ordinary local KV pages. Merge
requires an organism-only incoming archive, identical local axes, frame name,
site order and a common calibrated birth cloud within float64 tolerance.
It copies encoded records and never runs compression again. A repeated ID
fails the whole merge. Full import replaces both banks and supports mixed
KV and visit vaults. Omitting `reference_frame` retains the stored name.
Ordinary pages and their radar counters never include the visit keys in
`receiver.organism_ids`. Visit storage is independent of KV eviction.

The optional length-delimited bank precedes the vault's trailing SHA-256.
The digest detects corruption. Legacy and Wave 36 affine-offset vaults
without a bank retain their existing bytes, API and import behavior. Old
readers reject the extra bytes of a new bank. Upgrade both endpoints to
exchange visits. Use the actual blob length for on-disk cost and
`memory_byte_accounting()["organism_bank_bytes"]` for just the extension.

See the [prospective protocol](organism_protocol.md) for the disjoint
benchmark and the distinction between decision agreement and accuracy.

The [Track B results](organism_results.md) compare costs and errors for
geometry-only, bond-preserving and fully resumable records.
