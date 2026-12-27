# Track B pre-lock review

One cold read-only review. The report below predates the three small fixes.
The [initial development run](../results/organism_preservation_pilot_r1.json)
preserves the original combined history metric. It ran on a dirty development
tree using only the pilot seeds. It is excluded from all main summaries.

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY — R1. No P0 or P1 blockers found against `695f600b57`.** The reflected transport, residual reconstruction, symmetric K, antisymmetric A, continuation state and atomic rollback agree with the pinned Track A implementation. The paired readouts preserve candidate identities and distinguish accuracy from decision agreement.

Three non-blocking findings merit attention before lock.

- **P2 — Cross-split verification.** `gates/organism_preservation.py:258–263,294–299` checks trajectory uniqueness within each receipt. Verifying pilot and main independently never compares their trajectory hashes. Add a joint disjointness check as specified in `docs/organism_protocol.md:18–20`. No actual leakage was observed.
- **P2 — Continuation error reporting.** `gates/organism_preservation.py:241–242,278–280` collapses precision, both traces and information-gain errors into `next_history`. The individual maxima requested in `docs/organism_protocol.md:79–81` cannot be recovered from the rows. Record each separately.
- **P2 — Loss indicator.** `coherence_llm/foldcore_archive/organism_codec.py:115–123` permits a complete snapshot encoded with `bonds="none"` and full geometry to wake with `approximate=False`, despite dropping K, A and continuation. Missing components remain explicit and live restart is correctly refused. Clarify the flag’s scope or mark dropped supplied bonds as lossy.

**Verification:** All nine organism tests and three focused archive purity/import tests passed. I inspected the pinned Track A sensor and ranking implementation read-only. I did not run the benchmark, inspect prospective seed values, edit files or push changes.

**Recommendation:** Proceed to lock after addressing or recording these minor notes. No further full scientific review is warranted on the current evidence.

## Author disposition

The joint verifier now checks both seed sets and all write/query trajectory
hashes across splits. The driver reports precision, fast trace, slow trace and
information-gain errors separately. Dropping supplied bonds sets the loss
flag. The pilot is repeated with the locked format for joint verification.
No physics, seed, readout or ranking rule changed after the pilot.
