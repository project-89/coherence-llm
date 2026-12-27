# Track B prospective representation and wake check

**PRELIMINARY / EXPLORATORY.** This is a paired engineering measurement. We
report all arms, errors, decisions and negative controls descriptively. The
world is the replication unit. Four queries in a world share its birth state
and token bank. There are no significance tests or fitted thresholds.

## Lock and population

Use Track A b0cb065472df746459bf1c963d114af1ad53f1fa. Core
3be1ea8b56435c64bfadb9eea7ab393374e641f7 supplies the reason for storing
deformation. A rigid packet preserves pair distances. No theorem guarantees
floating-point transport, identification of a history or long-term replay.

Development uses 973100–973101 only. Run the main split 973200–973219 once
from a clean local commit after bounded review. Replay the same commit with
optimized Python. The pre-run digest binds source and protocol hashes, the
two peer pins, runtime versions, split and revision. Retain both split
receipts, including failed controls. Check disjointness by seed and SHA-256
of actual trajectories. No exclusions, even for poorly settled births.

Each seed spawns six independent NumPy streams for initialization, cue
centers, writes, queries, frame and future. Start 24 sites in 12 dimensions
from normalized Gaussian rows and Track A default living dynamics with a
settled birth attempt. Clone this birth for every history. Write and query
use separate banks of four noisy unit tokens per center (noise 0.16 on each
coordinate). Within a bank, replay the same tokens in orders 0123, 0213,
3120 and 3210, three sweeps of four blocks of four tokens, five steps per
token. Each end block is shared by two histories. Finish with a common
six-token alternating bridge in two other orthogonal directions at two
steps per token. The step interval is 0.1 throughout. Assign a random
permutation of four opaque visit IDs per world. No query enters a vault.
The histories are synthetic cyclic sequences with shared centers and a
shared bridge. They do not measure natural-language generalization.

## Readouts and controls

Fit each write by centered proper Procrustes plus the centroid correction
and take its endpoint residual. This is one deterministic representation,
not an inference of every rotation made during the history. Store the same
birth cloud and ordered site names once per vault. Compare the following
representations with actual serialized bytes, including envelope, calibration
axes, site labels, clocks and continuation metadata.

* **b** stores only translation, uses birth plus b for coordinate error and
  compares the offsets of independently fitted query and write.
* **R** uses the fitted rotation on birth and drops b. **Rb** keeps both.
* **rank2** and **int8** add two float64 singular factors of rank two or
  symmetric signed 8-bit residuals with one scale per cloud.
* **full** keeps all residuals. **bonds** adds the exact K and A triangles.
* **live8** and **live** keep full geometry and the sensor integrator state,
  with independent signed 8-bit scales or full precision for the two bonds.

For each arm write alternating visits into two source archives. Export,
import the first and merge the second in the same Haar-reflected chart,
save and import into a fresh receiver, then wake. Record total bytes of both
sources, merged bank bytes and complete saved bytes per world. Compare
before/after read bytes and generator state. Duplicate merge and a flipped
payload bit must fail with this state unchanged. Source sensor digests must
remain unchanged. Check ordered IDs, physical time, and chart. A failed
invariant aborts the run and requires a documented new lock for a repair.

Primary errors are the largest absolute coordinate difference from the
rotated live write and from rotating the source decode, separating codec
loss from chart transport. Report maximum residual and bond errors wherever
present. Exact geometry and reflected transport target <= 1e-14, and full
bonds must be equal. Each return ranks **all four** candidates with the
Track A flattened cosine and a 1e-12 margin floor. Ties abstain and count
as incorrect. Except for b, compare the uncompressed reflected query Z to
each stored reconstruction. Record correct IDs and agreement with direct
uncompressed decisions, including shared errors. This measures retrieval
given all candidates, independently of the archive radar.

For live arms also compare Track A internal chiral fields against intact
uninterrupted choices, immediately and after four common future random
unit cues, one step each, followed by four free steps. Advance independent
copies of queries and prototypes for the same duration. Include an explicit
negative control that clears A once at wake on otherwise intact prototypes
and allows A to evolve again. Report minimum Frobenius changes in K and A,
maximum absolute next-state errors in Z, K, A, traces, precision and total
information gain, plus clock and step-cap consistency. Compare against
uninterrupted clones placed in the same receiver chart before continuation.
This tests a finite horizon with internal access. It establishes neither
causal necessity of A for other readers nor stable indefinite replay.

## Replay

From the clean locked revision, with the project root on the import path
and a NumPy-only Python, point ZERO_NN to the pinned Track A checkout.
Redirect output outside tracked files until both runs finish.

    python3 -B -m gates.organism_preservation --zero-nn "$ZERO_NN" --split pilot > .venv/pilot.json
    python3 -B -m gates.organism_preservation --zero-nn "$ZERO_NN" --split main > .venv/main.json
    python3 -B -O -m gates.organism_preservation --zero-nn "$ZERO_NN" --split main > .venv/optimized.json
    cmp .venv/main.json .venv/optimized.json
    python3 -B -m gates.organism_preservation --verify .venv/pilot.json .venv/main.json

The verifier recomputes decisions from candidate scores and summaries from
per-world storage and per-visit measurements. Byte replay is scoped to the
same Python, NumPy and linear algebra environment.
