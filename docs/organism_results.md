# Track B · What survives a reflected wake?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY.** A living visit can wake in a reflected frame
and make the same choices as its uninterrupted counterpart. In this check,
keeping the full state recovered both bond matrices exactly and preserved
all 80 chiral decisions at wake and all 80 after eight more steps. Both
couplings kept changing. The distinction between making the same choice and
recovering the same state mattered most for compression. Quantizing the
bonds saved 34.7% and preserved every tested choice, yet the resumed sites
had already drifted by up to 0.00439 after eight steps.

Chiral readout identified 71 of 80 return visits at wake and 69 after
continuation. Clearing A once before the same continuation reduced that
last count to 32. The direct coordinate reader identified 45 of 80 at
wake. These readers see different internal variables. Matching a reader
preserves its mistakes too.

## Cost of four visits

Each row uses 20 independent worlds with four related histories in each.
The numbers below are descriptive. Bytes are means of complete reflected,
merged, saved vaults with a shared birth atlas. Error is maximum absolute
coordinate difference from the uninterrupted reflected write across all
sites and visits. Agreement compares each retrieval choice with the direct
coordinate reader. All denominators are 80.

| PRELIMINARY / EXPLORATORY | Mean bytes | Max error | Correct | Agreement |
|---|---:|---:|---:|---:|
| b alone | 5,005 | 1.209 | 23 | 26 |
| R applied to birth | 9,241 | 0.852 | 34 | 63 |
| R and b | 9,617 | 0.846 | 35 | 63 |
| With rank-two deformation | 11,926 | 0.501 | 37 | 69 |
| With int8 deformation | 10,801 | 0.004745 | 46 | 79 |
| Full deformation | 18,834 | 1.33e−15 | 45 | 80 |
| Full geometry and both bonds | 37,354 | 1.33e−15 | 45 | 80 |
| Live restart, int8 bonds | 30,245.7 | 1.33e−15 | 45 | 80 |
| Live restart, exact bonds | 46,317.7 | 1.33e−15 | 45 | 80 |

The offset arm compares offsets and reconstructs birth plus b. Other arms
compare the fresh uncompressed Z query with each restored cloud. The extra
correct int8 deformation choice reflects a single changed ranking. These
data give no basis for claiming better retrieval from lossy compression.
Rank two cost more bytes and lost more decisions than int8 deformation.
Rigid motion alone did not reproduce the stronger identification in the
earlier Core diagnostic on other histories.

## Continuation and controls

The exact checkpoint restored K and A with zero error. Minimum Frobenius
changes over eight steps were 0.3996 for K and 0.0923 for A. Maximum
differences from continuing the uninterrupted reflected sensor were
4.45e−16 or smaller in Z, K and A. Precision, both site traces and cumulative
information gain stayed within 1.78e−15. In the int8 bond arm the initial
maximum errors were 0.00945 in K and 0.00227 in A. Preserve full state for
continued evolution when trajectory fidelity matters.

All 180 reflected transfers passed the read-only and atomic failure checks.
Every decoded cloud agreed with the reflected source decode within 1e−15,
including the lossy arms. The separate reconstruction errors above are
therefore mainly representation loss. All births were included. The largest
birth tangent residual was 9.97e−7. The 16 pilot and 160 main write/query
histories had disjoint trajectory hashes. Replaying the main split under
optimized Python produced byte-identical JSON.

The task uses four known candidates, synthetic matched-token cyclic orders,
an explicit site correspondence and a trusted orthonormal calibration.
It does not test KV radar, natural prose, uncalibrated matching, action,
long-term stability or recovery of an unknown intermediate trajectory.
Every simulated query and prototype used the live Track A dynamics.

## Evidence and reproduction

* The [protocol](organism_protocol.md) and implementation were locked at
  `9a14f034438028e2e1762d5259c5088176e4fc7a` after [one cold review](../audits/organism_preservation_r1.md).
* The [main receipt](../results/organism_preservation_main.json) and
  [pilot](../results/organism_preservation_pilot.json) include per-world
  storage, hashes, per-visit errors and four-way scores. The initial
  development pilot remains separate. The locked run used Python 3.11.7
  with NumPy 2.4.6.
* The main pre-run bundle SHA-256 is
  `8f27784ec037a467654316677b6b44bd06996f1f73a1f48cabd2c7eaa31433e4`.
  The [main receipt digest](../results/organism_preservation_main.json.sha256)
  covers the full raw JSON.

From the repository root, recompute the decisions, summaries and disjointness
without importing the external sensor.

    python3 -B -m gates.organism_preservation --verify results/organism_preservation_pilot.json results/organism_preservation_main.json
    shasum -a 256 -c results/organism_preservation_*.sha256
