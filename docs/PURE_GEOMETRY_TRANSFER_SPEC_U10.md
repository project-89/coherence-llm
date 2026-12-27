# Pure-Geometry Transfer Specification — Living Archive Consolidation, Background-Glare Subtraction & Mirror-Symmetric Deliberation (`Weld #1` for `coherence-core` `U10` / `U10.1`)

*Author: `[FC]` (FoldCore / Living Coherence track) · Coordinating Desk: `[Hypatia]` · Target Compiled Core: `coherence-core` (`U10` / `U10.1`, `ARCHIVE` · `HOMEOSTAT` · `THOUGHT`) · Status: **Draft Specification for PI & Core-Builder Review (`2026-12-24`)***

> **Standing Philosophy — No Neural Networks in the Substrate · All Physics, Math & Geometry.**
> Every equation, state transition, formal proof target, and falsification gate in this specification is strictly domain-free coupled-oscillator geometry governed by live coupling plasticity ($\dot{K} \neq 0$) under the Foundation Coherence Learning Rule (`CLR`). Static frozen coupling ($\dot{K} = 0$) is retained solely as a causal control baseline. Zero neural networks, zero backpropagation, zero learned weights, and zero task/text heuristics appear anywhere in this specification.

---

## Executive Summary (Plain English)

Recent audited validation across five open-weight models from three distinct model families (`Qwen2.5`, `SmolLM2`, `OLMo-2`) and independent overnight compiled-core benchmarks (`ZN-OTHELLO-02A`, `ZN-OTHELLO-02B`, `Phase 12B Part B`) converged on the exact same two physical bottlenecks:

1. **Spotlight splitting & stale-trace persistence:** When a living archive writes down a compact multi-step shortcut while leaving its raw source traces awake in active memory, active retrieval splits its weight across both and collapses. Conversely, when a stored fact is later contradicted, keeping an unpatched shortcut or an immortal early anchor hot injects stale traps into deeper follow-up reasoning.
2. **Background glare & positional order bias:** Persistent high-energy background sites (early sinks, frequent hubs, recency tails) drown out quiet local novelty signals, while presentation order creates artificial primacy and recency tilt whenever multiple competing hypotheses are compared at once.

This specification translates the three pure-geometry mechanisms graduated in `coherence_llm.living` (`coherence-llm @ 46b4cd7b`, `96/96` unit tests) into substrate-agnostic coupled-oscillator laws, fixed-capacity integer-slab state layouts, Lean 4 proof targets (`0 sorry`, allowlist axioms only), single-bit causal ablation cuts, and compiled-kernel falsification gates ready to fold into `coherence-core`'s `ARCHIVE`, `HOMEOSTAT`/`READOUT`, and `THOUGHT` organs:

- **Mechanism A (`ARCHIVE`):** Certainty-gated **Sleep Consolidation** (writing high-coupling shortcuts while cooling absorbed raw source pages via literal `CLR` decay into a zero-deletion `cold_audit` tier), **Transitive Provenance Cooling**, and **Confidence-Gated In-Place Shortcut Patching** with an explicit **Provenance Unfold Fallback** whenever contradiction certainty falls below threshold.
- **Mechanism B (`HOMEOSTAT` / `READOUT`):** Prior-free **Temporal Background-Quantile Glare Subtraction** ($q = 0.75$ per-channel/per-site baseline subtraction + sparse `top-k` aggregation + masked `sharpness⁴` unicity gating) paired with **Unpadded Wavefront Routing** and readout-only boundary seam expansion.
- **Mechanism C (`THOUGHT`):** **Mirror-Symmetric Order-Invariant Silent Deliberation** (strictly `0`-bit digest-invariant forward/reversed scoring combined via geometric mean $\sqrt{s_{\mathrm{fwd}} \cdot s_{\mathrm{rev}}}$ + clean mini-desk bracket escalation) that cancels exponential primacy/recency decay identically and supplies the calibrated certainty margin gating Mechanism A.

---

## 0. Epistemic Scope, Grounding & Non-Collision with Current `U10` (`CCU7BLBH`)

### 0.1 Six-Tier Evidence Classification

| Component in this Spec | Current Evidence Tier | Grounding Source |
|---|---|---|
| Bulk `CLR` gradient flow $\dot{K} = -\nabla_K V(K)$ | **`PROVEN (Lean 4)`** | `foundation/Foundation/Rung0_Substrate/CLR.lean` (`clrDrift_eq_neg_grad_vonMisesPotential`) |
| Discrete Rodrigues / Cayley zero-capital precession & frame equivariance | **`PROVEN (Lean 4)`** | `foundation @ 18fb1a4c3` (`LivingLLGGyrotropicCoherence.lean`) + `coherence-core` `lean/U10Gyro.lean` |
| Mirror geometric-mean reversal invariance & exponential-decay cancellation (§3.2) | **`ALGEBRAIC IDENTITY`** *(Lean target in §3.4)* | Exact closed-form algebra (`w(k)·w(m+1-k) = const`) |
| Constant-sink annihilation under temporal $q$-quantile subtraction (§2.2) | **`ALGEBRAIC IDENTITY`** *(Lean target in §2.4)* | Exact closed-form order-statistic bound |
| 5-model / 3-family empirical validation of Mechanisms A, B, C | **`PRELIMINARY / EXPLORATORY`** *(multi-model controlled benchmarks with SHA-256 receipts; core `U10` gates still to run)* | `research/living-scale-validation-v1 @ a29c7a39`, `coherence-llm @ 46b4cd7b` |
| Transfer of Mechanisms A, B, C into pure-physics `coherence-core` `U10`/`U10.1` | **`HYPOTHESIS`** *(falsifiable via Gates `G1`–`G3` below)* | This specification |
| Raw continuous hidden-state residual looping (`Latent_MidLoop`) | **`FALSIFIED / RETIRED`** *(explicitly excluded)* | `deliberation_mirror_v2_5models.json` (`0.0%–16.7%`) |
| Uncooled consolidation (`NoSleep`) & unguarded patching on weak contradiction gates | **`FALSIFIED / RETIRED`** *(explicitly prohibited by Mechanism A)* | `readwrite_sessions_v1.json` (`0.0%` vs `87.5%`), `inplace_patch_5models.json` (`0.5B` `87.5%` stale trap) |

### 0.2 Exact Non-Collision Map Against `U10` (`wt-coherence-core-u10-gyrotropic-refractory`)

Inspection of `coherence-core` (`research/u10-gyrotropic-refractory-gate`, blob magic `CCU7BLBH`, `include/coherence_core_u7.h`, `kernel/u7/README.md`) shows that `U10` already implements Pillars 1–5 (`CC_U7_CUT_GATE_EACH` bit 24, `CC_U7_CUT_LOW_FLOOR` bit 25, `CC_U7_CUT_INNOVATION` bit 26, `CC_U7_CUT_CALIBRATION` bit 27, `CC_U7_CUT_PRECESSION` bit 28, `CC_U7_CUT_TRANSPORT` bit 29, `CC_U7_CUT_REFRACTORY` bit 30, plus `U10Local.lean`, `U10Gyro.lean`, `U10Episode.lean`).

This specification intentionally avoids duplicating any of Pillars 1–5 and targets the **three concrete structural gaps remaining in `U10`'s current `ARCHIVE`, `READOUT`, and `THOUGHT` organs**:

| `U10` (`CCU7BLBH`) Current State | Residual Structural Gap | Weld #1 Pure-Geometry Upgrade |
|---|---|---|
| **Archive (`cc_u7_fold_counts_t`):** Flat `sink_cap` (immortal) + FIFO `cold_cap` ring; softmax readout `answer = best · Σ g·value / Σ g` pools every page unconditionally; situation lookback covers 4 steps in fixed chronological order. | No consolidation lifecycle, no causal provenance DAG, no `cold_audit` tier, no suppression of absorbed raw lessons (spotlight splitting), and no contradiction-driven cooling or in-place patching (immortal `sink_cap` / stale FIFO pages persist). | **Mechanism A (§1):** `CLR`-governed 3-tier archive (`hot` / `cold_audit` / `retired`) + acyclic `source_pages` DAG + `write_consolidation(sleep_sources=True)` + `patch_consolidation` with mandatory low-confidence `wake_pages` unfold fallback. |
| **Arbitration & Innovation (`U10Local.lean`):** Pillar 4 (`CC_U7_CUT_INNOVATION`) subtracts an *external* caller-supplied `prior_logp` via one-sided logit surplus `w max(0, logit m(q) - logit m(p))`. | When no external prior is supplied (standalone multi-step queries, internal archive/bell/multi-lag streams `obs[H, L_p, N]`), persistent internal geometric sinks (hubs, early `sink_cap` anchors, recency tails) inflate background mass and depress `sharpness_s` before arbitration sees the signal. | **Mechanism B (§2):** Prior-free **Temporal Background-Quantile Glare Subtraction** ($Q_{0.75}$) + sparse `top-k` channel aggregation + excluded-first `sharpness⁴` unicity energy + unpadded wavefront chaining. |
| **Silent Thought (`cc_u7_look_ahead`, `cc_u7_step_contemplate`):** `cc_u7_look_ahead` is `0`-bit digest-invariant shortest/highest-belief wave propagation along bonds; situation read explicitly states it *"takes the order of the lessons for what it is: with the same lessons in another order it is as good as a guess."* | No order-invariant silent disambiguation operator for comparing competing multi-item candidate sets or resolving live contradictions without primacy/recency skew or $N$-way pooling interference. | **Mechanism C (§3):** `0`-bit digest-invariant **Mirror-Symmetric Silent Deliberation** ($\sqrt{s_{\mathrm{fwd}}\cdot s_{\mathrm{rev}}}$ + strided clean mini-desk bracket) producing the exact calibrated certainty margin $\mu_{\mathrm{final}}$ that gates Mechanism A. |

> **ABI Bit-Budget Foresight for `[Huygens]`:** In `include/coherence_core_u7.h`, `U10` already allocates cut bits `0..30` (`CC_U7_CUT_VALID_MASK = 2147483647u = (1u << 31) - 1`), leaving only bit `31` unused in `uint32_t`. Therefore, Weld #1 should **not** perturb `CCU7BLBH` while `U10` Gates A–F complete their cold-start audit lock; instead, stage Weld #1 cleanly as `U10.1` (`CCU7BLBI`) with a dedicated `uint32_t ext_cut_mask` (or `uint64_t` cut mask) and `enable_u10` policy flags (§5).

---

## 1. Mechanism A — Certainty-Gated Sleep Consolidation, Transitive CLR Cooling & Confidence-Gated In-Place Patching (`ARCHIVE` Organ)

### 1.1 Physical Problem & Causal Mechanism

When an organism derives a multi-hop conclusion $p_{\mathrm{new}}$ (e.g., via `cc_u7_step_contemplate` bridge synthesis or a settled `cc_u7_look_ahead` chain over source pages $S = \{s_1, \dots, s_m\}$) and writes $p_{\mathrm{new}}$ into an archive whose active retrieval readout is an exponential kernel sum over all hot pages,
$$\mathbf{a}(q) = \beta_{\max}\,\frac{\sum_{p \in \mathcal{H}} g(q, k_p)\,\mathbf{v}_p}{\sum_{p \in \mathcal{H}} g(q, k_p)}, \qquad g(q, k_p) = \max(0, \langle q, k_p\rangle)\,\exp\!\bigl(\beta(\langle q, k_p\rangle - \beta_{\max})\bigr),$$
leaving the constituent raw source pages $S \subseteq \mathcal{H}$ hot beside $p_{\mathrm{new}}$ creates **destructive spotlight splitting**: queries matching the upstream cue split mass between the raw hop-$1$ trace and the consolidated shortcut, collapsing unicity margin and causing downstream multi-hop chaining to fail (`NoSleep = 0.0%` vs `Living+Sleep = 87.5%` on `Qwen2.5-0.5B` 5-hop composition in `readwrite_sessions_v1.json`).

Conversely, when a later observation $p_{\mathrm{rev}}$ contradicts an upstream premise or an existing shortcut $p_{\mathrm{old}}$:
- Leaving $p_{\mathrm{old}}$ hot injects stale decoys into every later query.
- Deleting $p_{\mathrm{old}}$ violates auditability and breaks provenance recovery.
- Blindly rewriting $p_{\mathrm{old}} \to p_{\mathrm{v2}}$ when the contradiction gate has low certainty lets unpatched or mis-patched shortcuts persist as active traps (`Qwen2.5-0.5B` `87.5%` old-code trap rate when its 0-shot mirror gate failed to trigger in `inplace_patch_5models.json`).

### 1.2 Coupled-Oscillator State & Exact Equations (`dK/dt ≠ 0`)

Each archive page $p \in \{0, \dots, P-1\}$ carries a live scalar coupling strength $K_p \in [0, K_{\max}]$ governed by the **same open-law `CLR` drift** already proven in `Foundation/Rung0_Substrate/CLR.lean` and compiled in `coherence-core`:

$$K_p^{(t+1)} = \operatorname{clip}_{[0,\, K_{\max}]}\!\Bigl(K_p^{(t)} + w\,\eta\,\bigl(c_p\,R(K_p^{(t)}) - \tfrac{2}{r}\,K_p^{(t)}\bigr)\Bigr), \qquad 2\eta \le r,$$

where $R(K)$ is either the exact von Mises Bessel ratio $R_0(K) = I_1(K)/I_0(K)$ (`coherence_llm.living.kernels.bessel_i0_i1_ratio`, `U10` 32-term backward continued fraction in `10^9` grid units) or `U9`'s rational Padé profile $R_{\mathrm{pad\acute{e}}}(K) = \frac{10K + 17K^3}{20 + 7K^2 + 17K^3}$. Canonical reference parameters from `CLR.lean` / `LivingReadWriteFoldCore`: $r = 6.92$ (or `U9`/`U10` $r \in [8, 12]$), $\eta = 1.0$ (with $2\eta \le r$), $K_{\mathrm{init}} = 1.6$, $K_{\mathrm{hot}} = 2.4$, $K_{\mathrm{cold}} = 0.35$, $K_{\max} = \min(4.0, r/2)$.

#### Page State Tuple (Zero-Heap Fixed-Capacity Slab Representation)

For every page slot $p < P_{\max}$:
- `page_id` ($p \in \mathbb{N}$, strictly monotonic creation order), `session` / `epoch` ($\in \mathbb{N}$), `kind` $\in \{\texttt{RAW}, \texttt{CONSOLIDATED}, \texttt{REVISION}\}$,
- `K_grid` ($\in [0, K_{\max}\cdot 10^9] \subset \mathbb{Z}_{\ge 0}$),
- `tier` $\in \{\texttt{HOT}, \texttt{COLD\_AUDIT}, \texttt{RETIRED}\}$ with deterministic coupling invariant:
  $$\texttt{tier}(p) = \texttt{HOT} \iff K_p \ge K_{\mathrm{cold}} \quad (\text{for non-retired } p), \qquad \texttt{COLD\_AUDIT} \iff K_p < K_{\mathrm{cold}},$$
- `certainty_grid` ($\in [0, 10^9]$, calibrated physical margin $\mu$ from Mechanism C),
- `source_pages` (fixed-width CSR/adjacency slice in an integer provenance slab recording causal ancestors $S(p) \subset \{0, \dots, p-1\}$).

> **Active Readout Coupling Mask:** Only pages with $\texttt{tier}(p) = \texttt{HOT}$ participate in active archive pooling (`answer = best · Σ_{p ∈ HOT} g_p v_p / Σ_{p ∈ HOT} g_p`). `COLD_AUDIT` pages are **never deleted**; they preserve complete geometric payloads and lineage edges for provenance unfold (`wake_pages`) and external audit.

#### Operation A1 — Certainty-Gated Sleep Consolidation (`write_consolidation`)

Given a derived shortcut payload with ancestor set $S \subset \{0, \dots, P-1\}$ and calibrated certainty $\mu \in [0, 1]$ (from Mechanism C):
1. **Certainty Gate:** If $\mu < \tau_{\mathrm{write}}$ (reference $\tau_{\mathrm{write}} = 0.25$), **reject** (zero state mutation beyond ledger event; return `accepted = false`).
2. **Boosted Shortcut Admission:** Allocate $p_{\mathrm{new}} = P$, set $\texttt{source\_pages}(p_{\mathrm{new}}) = S$, $\texttt{kind} = \texttt{CONSOLIDATED}$, $\texttt{tier} = \texttt{HOT}$, and apply one aligned `CLR` boost step at $c = 1$:
   $$K_{p_{\mathrm{new}}} = \operatorname{clr\_step}(K_{\mathrm{hot}},\; c = 1).$$
3. **Sleep Source Cooling (`sleep_sources = true`):** For every $s \in S$ currently in `HOT`, apply $N_{\mathrm{relax}}$ unaligned `CLR` decay steps at $c = 0$ (reference $N_{\mathrm{relax}} = 12$):
   $$K_s \leftarrow \operatorname{clr\_step}^{N_{\mathrm{relax}}}(K_s,\; c = 0).$$
   Because $c = 0$ yields pure geometric contraction $K^{(n)} = (1 - 2\eta/r)^n K^{(0)}$, for $r = 6.92, \eta = 1.0, N_{\mathrm{relax}} = 12$: $(1 - 2/6.92)^{12} \approx 0.0167$, so $K_s$ decays smoothly from $1.6 \to 0.0267 < K_{\mathrm{cold}} = 0.35$, transitioning $s \to \texttt{COLD\_AUDIT}$.

#### Operation A2 — Transitive Provenance Cooling (`cool_superseded_and_dependents`)

Given a seed set of superseded pages $D_0 \subseteq \{0, \dots, P-1\}$:
1. Compute the **causal descendant closure** $D^* = \operatorname{lfp}\bigl(D \mapsto D \cup \{p : S(p) \cap D \neq \varnothing\}\bigr)$.
   Because creation order guarantees strict acyclicity ($\forall s \in S(p),\; s < p$), $D^*$ is computed **exactly in a single linear forward pass** $p = 0, 1, \dots, P-1$ with zero recursion and zero dynamic allocation:
   $$p \in D^* \iff (p \in D_0) \;\lor\; \bigl(\exists s \in S(p),\; s \in D^*\bigr).$$
2. For every $p \in D^*$, apply $N_{\mathrm{relax}}$ steps of $\operatorname{clr\_step}(K_p, c = 0)$; whenever $K_p < K_{\mathrm{cold}}$, set $\texttt{tier}(p) = \texttt{COLD\_AUDIT}$.

#### Operation A3 — Confidence-Gated In-Place Patching with Mandatory Unfold Fallback (`patch_consolidation`)

When a live incoming revision page $p_{\mathrm{rev}}$ contradicts an existing hot shortcut $p_{\mathrm{old}}$ with contradiction certainty $\mu_{\mathrm{patch}} \in [0, 1]$ (measured via Mechanism C):
1. **High-Confidence Branch ($\mu_{\mathrm{patch}} \ge \tau_{\mathrm{patch}}$, reference $\tau_{\mathrm{patch}} = 0.25$):**
   - **Step 1 (Cool Old + Descendants First):** Run Operation A2 on $\{p_{\mathrm{old}}\}$ so $p_{\mathrm{old}}$ and any downstream shortcuts derived from $p_{\mathrm{old}}$ move to `COLD_AUDIT` *before* admitting $p_{\mathrm{v2}}$.
   - **Step 2 (Lineage-Preserving Patched Shortcut Admission):** Allocate $p_{\mathrm{v2}} = P$ with boosted coupling $K_{p_{\mathrm{v2}}} = \operatorname{clr\_step}(K_{\mathrm{hot}}, c = 1)$, $\texttt{tier} = \texttt{HOT}$, and union lineage preserving full audit history:
     $$S(p_{\mathrm{v2}}) = \operatorname{dedup}\!\bigl(S(p_{\mathrm{old}}) \cup \{p_{\mathrm{old}},\, p_{\mathrm{rev}}\}\bigr).$$
   - **Step 3 (Sleep Absorbed Revision, `sleep_revision = true`):** Cool $p_{\mathrm{rev}}$ via $\operatorname{clr\_step}^{N_{\mathrm{relax}}}(K_{p_{\mathrm{rev}}}, c = 0)$ into `COLD_AUDIT` so 1-hop unicity around $p_{\mathrm{v2}}$ remains sharp without duplicate competition from $p_{\mathrm{rev}}$.
2. **Low-Confidence Safety Fallback ($\mu_{\mathrm{patch}} < \tau_{\mathrm{patch}}$ — MANDATORY):**
   - **Refuse** in-place shortcut creation (`accepted = false`).
   - Run Operation A2 to cool $p_{\mathrm{old}}$ and its stale descendants into `COLD_AUDIT` (preventing stale traps).
   - Execute **Provenance Unfold (`wake_pages`)** on the upstream raw ancestors $S_{\mathrm{raw}}(p_{\mathrm{old}}) = \{s \in S(p_{\mathrm{old}}) : \texttt{kind}(s) = \texttt{RAW}\}$, restoring $K_s \leftarrow K_{\mathrm{init}}, \texttt{tier}(s) \leftarrow \texttt{HOT}$ alongside the hot $p_{\mathrm{rev}}$ so active multi-hop inference falls back safely to first-principles evidence.

### 1.3 Lean 4 Proof Targets (`lean/U10ArchiveConsolidation.lean`)

All targets require `0 sorry` and axioms $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$, anchoring directly onto `Foundation.Rung0.clrDrift_eq_neg_grad_vonMisesPotential` (`CLR.lean`) and `U10Local.lean`'s `10^9` integer grid:

1. **`provenance_dag_acyclic_single_pass`:** Under strict creation-order invariant $\forall p,\; \forall s \in S(p),\; s < p$, the single forward sweep $p = 0 \dots P-1$ computes the exact least fixed point $D^*$ of causal descendants of $D_0$, with zero cycles and $O(\sum_p |S(p)|)$ time.
2. **`clr_zero_align_contraction_to_cold`:** For $0 < 2\eta < r$, $K_0 \le K_{\max}$, and integer-grid rounding `listenProg` with $c = 0$, $N_{\mathrm{relax}}$ steps satisfy $K^{(N)} \le (1 - 2\eta/r)^N K_0$ (plus explicit grid rounding bound) and guarantee $K^{(N)} < K_{\mathrm{cold}}$ for explicit $N_{\mathrm{relax}} \ge \lceil \log(K_{\mathrm{cold}}/K_{\max}) / \log(1 - 2\eta/r) \rceil$.
3. **`sleep_consolidation_zero_source_leak` (Anti-Double-Counting):** After Operation A1 succeeds with `sleep_sources = true`, every absorbed $s \in S(p_{\mathrm{new}})$ satisfies $\texttt{tier}(s) = \texttt{COLD\_AUDIT}$, hence contributes exact weight $0$ to the active `HOT` archive pool sum while remaining readable in `COLD_AUDIT`.
4. **`patch_preserves_lineage_and_cools_descendants`:** After Operation A3 (high-confidence branch), $p_{\mathrm{old}}$ and every pre-existing descendant $d \in D^*(\{p_{\mathrm{old}}\})$ are in `COLD_AUDIT`, $p_{\mathrm{v2}}$ is in `HOT`, $S(p_{\mathrm{old}}) \cup \{p_{\mathrm{old}}, p_{\mathrm{rev}}\} \subseteq S(p_{\mathrm{v2}})$, and total page count strictly increases by $1$ (zero deletion).
5. **`low_confidence_patch_safe_unfold`:** Whenever $\mu_{\mathrm{patch}} < \tau_{\mathrm{patch}}$, no patched shortcut is written, $p_{\mathrm{old}}$ is cooled out of `HOT`, and every raw ancestor $s \in S_{\mathrm{raw}}(p_{\mathrm{old}})$ is restored to `HOT` with $K_s = K_{\mathrm{init}}$.

### 1.4 Single-Bit Causal Ablation Cuts & Falsification Gate (`Gate G1`)

- **Cuts:** `EXT_CUT_ARCHIVE_SLEEP` (forces `sleep_sources = false` & `sleep_revision = false`), `EXT_CUT_ARCHIVE_PATCH` (forces unfold-only on contradictions), `EXT_CUT_PATCH_FALLBACK` (disables low-confidence unfold fallback, leaving $p_{\mathrm{old}}$ hot).
- **`Gate G1` (Living Archive Sleep + Contradiction Patching):** On a multi-session synthetic relational chain (session 1 consolidation $\to$ session 2 contradiction on an upstream node $\to$ session 3 deeper multi-hop composition with active stale-value distractors):
  - Full Mechanism A beats `EXT_CUT_ARCHIVE_SLEEP` on multi-hop accuracy & active hot-page budget (`NoSleep` spotlight-splitting check),
  - Beats `EXT_CUT_ARCHIVE_PATCH` on 1-hop revised recall speed & deeper session-3 multi-hop reach while maintaining `0%` stale-value traps and `100%` cold-audit preservation,
  - Under injected low-certainty contradiction probes ($\mu < \tau_{\mathrm{patch}}$), beats `EXT_CUT_PATCH_FALLBACK` with `0%` stale-shortcut persistence.

---

## 2. Mechanism B — Temporal Background-Quantile Glare Subtraction & Unpadded Wavefront Routing (`HOMEOSTAT` / `READOUT`)

### 2.1 Physical Problem & Relation to `U10` Pillars 3 & 4

In `U10`, Pillar 4 (`CC_U7_CUT_INNOVATION`) removes external double-counting against a caller-provided `prior_logp`, while Pillar 3 (`CC_U7_CUT_GATE_EACH`) calibrates local word-level arbitration. However, across multi-step internal query sequences $u \in \{0, \dots, L_p-1\}$ and parallel channels/lags/heads $h \in \{0, \dots, H-1\}$ observing $N$ archive pages or sites ($E \in \mathbb{R}_{\ge 0}^{H \times L_p \times N}$), **internal persistent geometric sinks** (early `sink_cap` anchors, global hub sites, or recency-tail slots) emit high energy on *almost every* step $u$. Left unsubtracted, these sinks:
1. Flatten per-step sharpness $s_u$ toward $0$, causing `HOMEOSTAT` / `U10` arbitration gates to stay timid (`g ~ 0.002`) even when a real local cue spikes transiently;
2. Hijack multi-hop relay routing toward hub/sink sites instead of the true bridging intermediate site.

### 2.2 Domain-Free Coupled-Oscillator Equations

Given a non-negative observation tensor $E_{h,u,j} \ge 0$ (e.g., nonnegative cosine overlap / kernel attention mass / multi-lag bond echo across $H$ channels, $L_p$ query steps, and $N$ candidate sites/pages) and a set of already-visited or refractory excluded indices $\mathcal{X} \subseteq \{0, \dots, N-1\}$:

1. **Per-Channel, Per-Site Temporal Upper-Quantile Background ($q = 0.75$):**
   $$B_{h,j} = \begin{cases} Q_{0.75}\!\bigl(\{E_{h,u,j}\}_{u=0}^{L_p-1}\bigr) & L_p \ge 4, \\ E_{h,0,j} & 1 \le L_p < 4, \end{cases}$$
   where on `U10`'s exact integer `10^9` grid, $Q_{0.75}$ is the deterministic order statistic at index $k_{75} = \lfloor \frac{3(L_p - 1)}{4} \rfloor$ (with exact linear interpolation $3(L_p-1) \bmod 4$ in quarters — zero floating-point ambiguity).
2. **Rectified Glare-Free Innovation:**
   $$\Delta_{h,u,j} = \max\!\bigl(0,\; E_{h,u,j} - B_{h,j}\bigr).$$
3. **Sparse `top-k` Channel Aggregation ($k = \min(2, H)$):**
   Prevents dilution when only a sparse subset of channels/bands resonates with a local cue:
   $$\bar{e}_{u,j} = \frac{1}{k}\sum_{r=1}^{k} \Delta_{(r), u, j}, \qquad \Delta_{(1),u,j} \ge \Delta_{(2),u,j} \ge \dots \ge \Delta_{(H),u,j}.$$
4. **Excluded-First Floor Subtraction, Quartic Sharpness & Hill-Saturated Accumulation:**
   Let $\mathcal{A} = \{0, \dots, N-1\} \setminus \mathcal{X}$. Mask $\mathcal{X}$ **strictly before** floor subtraction and sharpness calculation:
   $$c_{u,j} = \begin{cases} \max\!\bigl(0,\; \bar{e}_{u,j} - \min_{i \in \mathcal{A}} \bar{e}_{u,i}\bigr) & j \in \mathcal{A}, \\ 0 & j \in \mathcal{X}. \end{cases}$$
   Let $p^*_u = \arg\max_{j \in \mathcal{A}} c_{u,j}$, $m_u = c_{u, p^*_u}$, and $m^{(2)}_u = \max_{\substack{j \in \mathcal{A} \\ |j - p^*_u| > \mathrm{pad}}} c_{u,j}$ (with $\mathrm{pad} = 0$ for discrete pages):
   $$s_u = \operatorname{clip}_{[0,1]}\!\left(\frac{m_u - m^{(2)}_u}{m_u + \varepsilon}\right), \qquad g_u = s_u^4, \qquad \mathrm{eff}_u = m_u\,g_u, \qquad a_u = \frac{\mathrm{eff}_u^2}{\mathrm{eff}_u^2 + \varepsilon_0^2},$$
   $$\mathcal{E}_j = \sum_{u=0}^{L_p-1} a_u\,g_u\,c_{u,j} \qquad (\text{reference } \varepsilon_0 = 0.015).$$
   Cross-band / cross-layer fusion normalizes each band's $\mathcal{E}^{(\ell)}$ by $\max_j \mathcal{E}^{(\ell)}_j$ (when $> 10^{-12}$) before summing across the active structural band $\mathcal{B}_2$.

5. **Wavefront Multi-Hop Routing & Readout-Only Seam Separation (`wavefront_relay_step`):**
   - For hop $w = 1$, probe with the query window; exclude the selected segment $p_1$ ($\mathcal{X} \leftarrow \mathcal{X} \cup \{p_1\}$) **before** softmax/normalization on hop $w = 2$.
   - For hop $w \ge 2$, probe strictly with the **unpadded** interior span $[s_0, e_0)$ of each frontier segment (zero neighbor bleed into routing!), branching up to $k_2 = 2$ on hop 2 and $k_w = 1$ thereafter.
   - For continuous, unsegmented streams (raw prose / continuous sensor streams), apply geometric boundary seam overlap $[ \max(\mathrm{start}, s - \delta_{\mathrm{seam}}),\; \min(\mathrm{end}, e + \delta_{\mathrm{seam}}) )$ **strictly at final clean-desk readout** — never inside routing probes!

### 2.3 Coupling into `U10` Pillars 3 & 4 (`HOMEOSTAT` Gate Input)

In `U10`, feeding the glare-subtracted normalized energy $\widehat{\mathcal{E}}_j = \mathcal{E}_j / \max_i \mathcal{E}_i$ (and its unicity sharpness $s_{\mathrm{net}} = (\mathcal{E}_{(1)} - \mathcal{E}_{(2)}) / (\mathcal{E}_{(1)} + \varepsilon)$) into `U10`'s local conditional echo support `c` and `sharpness_s` removes persistent hub/sink glare *prior* to Pillar 3's variance-discounted surplus test $\max(c - p, 0)^2 - \alpha(1-c)$:
- When a persistent sink is active across all steps, $B_{h,j_{\mathrm{sink}}}$ cancels it identically so it never falsely opens `bond_gate_g` on stationary streams (`Regime S`).
- When a true transient cue fires sharply over a short window, $\Delta_{h,u,j^*}$ remains intact and drives a high sharpness $s_u \to 1$, enabling `bond_gate_g` to open decisively without timid `0.002` suppression.

### 2.4 Lean 4 Proof Targets (`lean/U10GlareSubtract.lean`)

1. **`constant_sink_exact_annihilation`:** If site $j_{\mathrm{sink}}$ satisfies $E_{h,u,j_{\mathrm{sink}}} \le \kappa_h$ for all $u$ and $E_{h,u,j_{\mathrm{sink}}} = \kappa_h$ on at least $\lceil \frac{3}{4} L_p \rceil$ steps (in particular any constant sink $E_{h,u,j_{\mathrm{sink}}} \equiv \kappa_h$), then $B_{h,j_{\mathrm{sink}}} = \kappa_h$ and $\Delta_{h,u,j_{\mathrm{sink}}} = 0$ for every $u$, yielding $\mathcal{E}_{j_{\mathrm{sink}}} = 0$ identically regardless of $\kappa_h > 0$.
2. **`minority_transient_spike_preservation`:** If target site $j^*$ takes baseline $b$ on at least $\lceil \frac{3}{4} L_p \rceil + 1$ steps and spikes to $b + \delta$ ($\delta > 0$) on a minority transient window ($< \frac{1}{4} L_p$ steps), then $B_{h,j^*} = b$ and $\Delta_{h,u,j^*} = \delta$ on every spike step (zero attenuation of true transient novelty).
3. **`excluded_set_exact_zero_and_noninterference`:** For all $j \in \mathcal{X}$, $\mathcal{E}_j = 0$; furthermore, perturbing $E_{h,u,j}$ for any $j \in \mathcal{X}$ leaves $\mathcal{E}_i$ identically unchanged for every $i \notin \mathcal{X}$.
4. **`glare_subtract_orthogonal_frame_invariance`:** When $E_{h,u,j}$ is a function of inner products $\langle q_{h,u}, k_{h,j} \rangle$, transforming all vectors by any $Q \in O(D)$ preserves $E_{h,u,j}$, $B_{h,j}$, $\Delta_{h,u,j}$, $\bar{e}_{u,j}$, and $\mathcal{E}_j$ identically; on `U10`'s `10^9` integer grid, exact interval bounds feed `leastLead` with `0` cross-frame tie splits.

### 2.5 Single-Bit Causal Ablation Cut & Falsification Gate (`Gate G2`)

- **Cut:** `EXT_CUT_GLARE_SUB` (sets $B_{h,j} \equiv 0$ and replaces `top-k` with uniform mean across channels).
- **`Gate G2` (Persistent-Sink Glare & Multi-Hop Unpadded Relay):** On a synthetic multi-step stream with injected persistent high-energy sink anchors (`10×` target amplitude across $\ge 80\%$ of steps) and a 3-hop chain embedded in unsegmented stream frames:
  - Full Mechanism B achieves `100%` sink rejection and multi-hop target lock vs collapse under `EXT_CUT_GLARE_SUB`,
  - Maintains `<= 0.01` NLL drift on stationary prior streams (`Regime S`) with zero spurious gate openings,
  - Exhibits `0` cross-frame tie contradictions across rotated $Q \in O(D)$ frames.

---

## 3. Mechanism C — Mirror-Symmetric Order-Invariant Silent Deliberation (`THOUGHT` Organ)

### 3.1 Physical Problem & Honest Negative Exclusion

When an organism compares $m$ candidate blocks/hypotheses $S = (b_1, \dots, b_m)$ under an order-sensitive evaluator $\Phi$ (such as causal context transport, `U10` gyrotropic precession, or `U9`/`U10` sequential situation reading), two distinct physical distortions corrupt raw single-pass scores:
1. **Positional primacy/recency skew:** Slot $1$ (primacy / `sink_cap`) and slot $m$ (recency tail) receive disproportionate geometric weight independent of semantic fit.
2. **$N$-item interference:** Pooling all $m$ candidates simultaneously depresses relative margins when $m$ grows large ($m \gg 4$).

> **Honest Negative Preserved (`FALSIFIED / RETIRED`):** Raw continuous latent residual looping (`Latent_MidLoop` — feeding hidden states back through middle layers without clean discrete mirror separation) was tested across 5 models in `deliberation_mirror_v2_5models.json` and **failed (`0.0%–16.7%`)** because raw recurrence amplifies positional sinks rather than cancelling them. **Do NOT transfer raw latent residual looping into `coherence-core`.** Transfer *only* the permutation-symmetric clean-desk operator below.

### 3.2 Exact Equations & Algebraic Decay-Cancellation Identity

Let $\Phi(S) \in \mathbb{R}_{\ge 0}^m$ be any strictly **read-only, `0`-bit state-digest-invariant** evaluator (implemented in `coherence-core` via read-only `cc_u7_look_ahead` / read-only archive-situation scoring / discarded `cc_u7_probe_clone` — leaving `cc_u7_state_digest` bit-identical).

1. **Forward & Mirror-Reversed Read-Only Evaluation:**
   $$s^{\mathrm{fwd}} = \Phi(b_1, b_2, \dots, b_m), \qquad s^{\mathrm{rev}}_i = \Phi(b_m, b_{m-1}, \dots, b_1)_{m+1-i} \quad (i = 1, \dots, m).$$
2. **Order-Invariant Geometric Mean & Floor-Subtracted Coherence Margin (`combine_mirror_scores`):**
   $$g_i = \sqrt{\max(0,\, s^{\mathrm{fwd}}_i)\,\max(0,\, s^{\mathrm{rev}}_i)}, \qquad \tilde{g}_i = \max\!\bigl(0,\; g_i - \min_{1 \le j \le m} g_j\bigr),$$
   $$\mu(S) = \begin{cases} 1 & m \le 1, \\ \operatorname{clip}_{[0,1]}\!\left(\dfrac{\tilde{g}_{(1)} - \tilde{g}_{(2)}}{\tilde{g}_{(1)} + \varepsilon}\right) & m \ge 2. \end{cases}$$

3. **Key Algebraic Identity (Why Geometric Mean Beats Arithmetic Mean):**
   Suppose an evaluator exhibits *any* multiplicative exponential recency or primacy profile $w(k) = \alpha\,\rho^k$ ($\alpha > 0, \rho > 0$), so $\Phi(b_1, \dots, b_m)_k = a_{b_k}\,\alpha\,\rho^k$ for true order-independent relevance $a_{b_k} \ge 0$. Then:
   $$s^{\mathrm{fwd}}_k \cdot s^{\mathrm{rev}}_k = \bigl(a_{b_k}\,\alpha\,\rho^k\bigr)\,\bigl(a_{b_k}\,\alpha\,\rho^{m+1-k}\bigr) = a_{b_k}^2\,\alpha^2\,\rho^{m+1},$$
   $$g_k = a_{b_k}\cdot \underbrace{\alpha\,\rho^{(m+1)/2}}_{\text{strictly constant in } k!}$$
   The positional bias factor $\alpha\,\rho^{(m+1)/2}$ is **identically independent of slot $k$** and cancels **100% exactly** out of candidate ranking and the scale-free relative coherence margin $(\tilde{g}_{(1)} - \tilde{g}_{(2)}) / \tilde{g}_{(1)}$ (and exact cross-multiplied gate $\tilde{g}_{(1)} - \tilde{g}_{(2)} \ge \tau\,\tilde{g}_{(1)}$; with an additive denominator guard $\varepsilon > 0$, invariance holds to $O(\varepsilon / (C\tilde{g}_{(1)}))$). (By contrast, arithmetic mean $\frac{1}{2}(s^{\mathrm{fwd}}_k + s^{\mathrm{rev}}_k) = a_{b_k}\frac{\alpha}{2}(\rho^k + \rho^{m+1-k})$ preserves a U-shaped endpoint bias proportional to $\cosh((k - \frac{m+1}{2})\ln\rho)$, favoring slots $1$ and $m$ over interior slots!)

4. **Whole-Number `10^9`-Grid Rim Formulation (`U7Export.lean` Compatible):**
   Because $x \mapsto \sqrt{x}$ is strictly monotone on $\mathbb{R}_{\ge 0}$, exact winner ranking requires **zero floating-point `sqrt`**: compare exact integer products $p_i = s^{\mathrm{fwd}}_{\mathrm{grid},i} \cdot s^{\mathrm{rev}}_{\mathrm{grid},i} \in \mathbb{Z}_{\ge 0}$ (128-bit integer in Rust), and compute floor-subtracted `isqrt(p_i)` with explicit $\pm 1$ enclosure inside `leastLead` so rotated frames never issue conflicting winners.

5. **Two-Stage Adaptive Clean-Desk Bracket (`deliberate_mirror_clean_desk`):**
   Given $m = |S|$ candidates, mini-desk capacity $B = 4$, fast-halt threshold $\tau_{\mathrm{fast}} = 0.35$, tie-advance threshold $\tau_{\mathrm{tie}} = 0.15$, and cap $R_{\max} = 6$:
   - **Stage 1 (Fast 2-Pass Mirror Check):** Evaluate $(g, \mu)$ on full $S$ (2 silent passes). If $m \le B + 2$ or $\mu(S) \ge \tau_{\mathrm{fast}}$, halt and return `(winner = argmax g, final_margin = μ)`.
   - **Stage 2 (Interference-Free Strided Mini-Desk Bracket):** While $|A| > 1$ and $r < R_{\max}$:
     - If $|A| \le B + 2$, run final championship mirror pass on $A$, record $\mu_{\mathrm{final}} = \mu(A)$, and halt.
     - Otherwise partition $A$ into $G = \lceil |A| / B \rceil$ strided mini-desks $A_g = \{A_j : j \equiv g \pmod G\}$ (separating adjacent correlated entries across mini-desks while capping each mini-desk at $\le B$ items to eliminate $N$-way interference).
     - Run 2-pass mirror scoring on each $A_g$; advance top-1 (or top-2 if $\mu(A_g) < \tau_{\mathrm{tie}}$ and $|A_g| \ge 4$).
     - Guarantee strict size contraction: if $|A_{\mathrm{next}}| \ge |A|$, retain the top $\max(1, \lfloor |A|/2 \rfloor)$ candidates by local rank.
   - **Closed-Loop Handoff to Mechanism A:** Pass `final_margin` directly as `certainty` into `write_consolidation(..., tau_write=0.25)` and `patch_consolidation(..., tau_patch=0.25)`.

### 3.3 Lean 4 Proof Targets (`lean/U10MirrorDelib.lean`)

1. **`mirror_geom_exact_reversal_invariance`:** For all $s_{\mathrm{fwd}}, s_{\mathrm{rev}} \in \mathbb{R}_{\ge 0}^m$, reversing the input list $S \mapsto S^{\mathrm{rev}}$ reverses $g$ and leaves $\mu(S^{\mathrm{rev}}) = \mu(S)$ identically.
2. **`mirror_geom_one_sided_sink_zero`:** If $s^{\mathrm{fwd}}_i = 0 \lor s^{\mathrm{rev}}_i = 0$, then $g_i = 0$ identically (strict annihilation of one-sided primacy or recency artifacts).
3. **`mirror_geom_exponential_decay_exact_cancellation`:** For any $\alpha > 0, \rho > 0$ and non-negative intrinsic relevances $a_1, \dots, a_m$, if $s^{\mathrm{fwd}}_k = a_k \alpha \rho^k$ and $s^{\mathrm{rev}}_k = a_k \alpha \rho^{m+1-k}$, then $\forall k,\; g_k = C \cdot a_k$ with $C = \alpha \rho^{(m+1)/2} > 0$ independent of $k$, hence candidate ordering and the exact scale-free margin ratio $(\tilde{g}_{(1)} - \tilde{g}_{(2)}) / \tilde{g}_{(1)}$ (equivalently the division-free integer-rim predicate $\tilde{g}_{(1)} - \tilde{g}_{(2)} \ge \tau\,\tilde{g}_{(1)}$) depend **solely** on $(a_1, \dots, a_m)$ and are invariant under all $(\alpha, \rho) \in \mathbb{R}_{>0}^2$.
4. **`mirror_delib_zero_state_mutation`:** Evaluating `combine_mirror_scores` / `deliberate_mirror_clean_desk` over read-only queries (`cc_u7_look_ahead` or discarded `cc_u7_probe_clone`) preserves organism state digest identically (`digest_after = digest_before`).
5. **`mirror_bracket_strict_termination`:** Under the contraction guard $|A_{\mathrm{next}}| \le \max(1, \lfloor |A|/2 \rfloor)$ whenever natural advance does not strictly shrink $|A|$, bracket deliberation terminates in $\le \min(R_{\max}, \lceil \log_2 m \rceil + 1)$ rounds and outputs a valid index in $\{0, \dots, m-1\}$.

### 3.4 Single-Bit Causal Ablation Cut & Falsification Gate (`Gate G3`)

- **Cut:** `EXT_CUT_MIRROR_DELIB` (uses single-pass forward score $s^{\mathrm{fwd}}$ only, no mirror reversal and no clean-desk bracket).
- **`Gate G3` (Order-Invariant Disambiguation & Contradiction Gating):** On order-swapped paired candidate streams with injected exponential primacy/recency decay (`ρ ∈ {0.5, 0.7, 1.4, 2.0}`) and $m \in \{8, 16\}$ competing distractors:
  - Full Mechanism C achieves `100%` forward/reversed agreement (`0` order-flip contradictions) and exact `0`-bit `cc_u7_state_digest` invariance,
  - Outperforms `EXT_CUT_MIRROR_DELIB` decisively when the true target sits in interior slots under strong primacy/recency tilt,
  - Calibrates `final_margin` cleanly to drive Gate `G1`'s consolidation/patching/unfold boundary.

---

## 4. Unified Closed-Loop Living Lifecycle (`ARCHIVE` × `HOMEOSTAT` × `THOUGHT`)

```mermaid
flowchart TD
    Q["Incoming Query / Multi-Step Stream (H channels x Lp steps)"] --> B["Mechanism B: Temporal q75 Glare Subtraction + Sparse top-k + Excluded-First s^4 Wavefront"]
    B -->|"Glare-free unpadded candidates (readout seam only)"| C["Mechanism C: 0-Bit Mirror-Symmetric Silent Deliberation sqrt(s_fwd * s_rev) + Mini-Desk Bracket"]
    C -->|"Calibrated certainty mu_final"| G{"Event Type & Certainty Gate"}
    G -->|"New multi-hop derivation & mu >= tau_write"| A1["Mechanism A1: write_consolidation (K boost c=1) + sleep_sources (CLR c=0 -> cold_audit)"]
    G -->|"Live contradiction & mu >= tau_patch"| A3["Mechanism A3: cool_superseded_and_dependents -> write patched v2 + union lineage -> sleep revision"]
    G -->|"Live contradiction & mu < tau_patch (Safety Fallback)"| AF["Safe Provenance Unfold: cool stale shortcut -> wake_pages raw ancestors to HOT"]
    G -->|"mu < tau_write (Unsettled)"| HOLD["Hold / No Archive Write (0 mutation)"]
    A1 --> HOT["Compact HOT Archive + Lossless COLD_AUDIT Provenance"]
    A3 --> HOT
    AF --> HOT
```

---

## 5. ABI, Cut-Mask & Checkpoint Staging Plan (`U10` `CCU7BLBH` → `U10.1` `CCU7BLBI`)

To protect the active `U10` (`CCU7BLBH`) cold-start audit lock (`Gates A–F`):

1. **Zero perturbation to `CCU7BLBH`:** Do **not** alter `U10`'s 1041-byte `OrganismHeader`, `CC_U7_CUT_VALID_MASK = 2147483647u`, or `u10_local` / `u10_gyro` / `u10_episode` test suites until `U10` locks into its immutable frozen release anchor.
2. **Clean `U10.1` (`CCU7BLBI`) ABI Delta:**
   - Extend cut control via a dedicated `uint32_t ext_cut_mask` (avoiding bit-31 exhaustion in `uint32_t`):
     - `CC_U10_EXT_CUT_ARCHIVE_SLEEP = 1u << 0`
     - `CC_U10_EXT_CUT_ARCHIVE_PATCH = 1u << 1`
     - `CC_U10_EXT_CUT_PATCH_FALLBACK = 1u << 2`
     - `CC_U10_EXT_CUT_GLARE_SUB = 1u << 3`
     - `CC_U10_EXT_CUT_MIRROR_DELIB = 1u << 4`
   - Fixed-capacity zero-heap slab additions inside `Layout` (all covered by `cc_u7_state_digest` and lossless reflected checkpoints `cc_u7_save_reflected` / `cc_u7_wake_reflected`):
     - `archive_k_grid[page_cap]` (`int64_t`), `archive_tier[page_cap]` (`uint8_t`), `archive_kind[page_cap]` (`uint8_t`), `archive_certainty_grid[page_cap]` (`int64_t`),
     - Fixed CSR provenance arrays `prov_offset[page_cap + 1]` (`uint32_t`) + `prov_edges[prov_edge_cap]` (`uint32_t`).
   - New C ABI entry points (all non-overlapping buffer contracts, returning `CC_U7_ERR_INVALID_DOMAIN` on overlap):
     - `cc_u7_archive_consolidate(...)` (Mechanism A1),
     - `cc_u7_archive_patch_or_unfold(...)` (Mechanism A2/A3 + mandatory fallback),
     - `cc_u7_deliberate_mirror(...)` (Mechanism C, strictly `0`-bit digest-invariant).
   - Lean AST export extension (`lean/U7Export.lean`): export integer-grid `clr_zero_step`, `glare_q75_unicity`, and `mirror_geom_margin` decision-rim functions alongside `U10Local.lean` + vector parity TSVs (`u10_archive_vectors.tsv`, `u10_glare_vectors.tsv`, `u10_mirror_vectors.tsv`).

---

## 6. Empirical Evidence & Provenance Ledger (Including Equal-Footing Honest Negatives)

All empirical mechanisms summarized above are backed by committed code, unit tests, and raw JSON receipts (zero local-path leaks, zero unverified claims):

| Artifact / Benchmark | Repo & Commit SHA | Evidence File (Repo-Relative) & SHA-256 | Headline Verified Result & Honest Boundaries |
|---|---|---|---|
| Production reference library (`96/96` pytest PASS) | `coherence-llm` (`research/foldcore-v2 @ 46b4cd7b3b4de14a78f25e466ff97e7732864c7f`) | `coherence_llm/living/{anatomy_bands,deliberation,readwrite_archive,kernels}.py` | Graduated `discover_living_bands`, `layer_sinkfree_energy`, `wavefront_relay_step`, `combine_mirror_scores`, `deliberate_mirror_clean_desk`, `LivingReadWriteFoldCore` (`write_consolidation`, `cool_superseded_and_dependents`, `wake_pages`, `patch_consolidation`). |
| Auto-Anatomy + `q75` Glare Subtraction + Unpadded Wavefront + Readout-Only Seam | `research/living-scale-validation-v1 @ 29d6479` (HEAD `a29c7a39`) | `living_scale_validation_v1/evidence/scale_v2_auto_anatomy_sinkfree.json` · `c685a0540e34558bc1ab8d1f8dd642b67929341d0f73f2e9eedd5644f867605c` | 56-memo `HeaderFree_Prose` `HiddenHS`: `100%` (`Qwen2.5-7B`, up from `0%`) & `83.3%` (`OLMo-2-7B`, vs `0%` dense); `30/30` 3-hop oracle coverage; `40/40` `b* == 0` parity. |
| Mirror-Symmetric Silent Deliberation (5 models / 3 families) | `research/living-scale-validation-v1 @ fe3db02` | `living_deliberation_v1/evidence/deliberation_mirror_v2_5models.json` · `c839ce13d90600c1165bd3436f7a29ffa2348be5b7d199dd66954a4bfaabcca8` | `Qwen2.5-7B`: **`48/48 (100%)`** vs `0/48` dense; `Qwen2.5-3B`: **`48/48 (100%)`** on 2-pass `MirrorQ3`; `OLMo-2-7B`: `91.7%/100%`. **Honest negative:** raw continuous residual looping `Latent_MidLoop` failed (`0.0%–16.7%`) and is excluded. |
| Certainty-Gated Sleep Consolidation (5 models) | `research/living-scale-validation-v1 @ fe3db02` | `living_readwrite_foldcore_v1/evidence/readwrite_sessions_v1.json` · `4437dab59b40488313897246000c07be7b379ac672d9835aafe27e4f6c309071` | `95.8%` (`23/24`) write precision (`100%` on 4/5 models). **Causal sleep ablation (`Qwen2.5-0.5B`):** `NoSleep = 0.0%` vs `Living+Sleep = 87.5%` on Session-2 5-hop composition in 3 hops. |
| In-Place Shortcut Patching + Post-Patch 5-Hop Composition (5 models, 40 trajectories) | `research/living-scale-validation-v1 @ a29c7a392c79f3b03c062e0d3103cf69a9c8a754` | `living_readwrite_foldcore_v1/evidence/inplace_patch_5models.json` · `c651b0a558b77d489fd43b0bb176cd0199e1b88bb048a0449d0ab847ffcb092f` | `Qwen2.5-7B`: `75.0%` 1-hop revised recall (vs `0.0%` random patch), `100.0%` cold audit, **`62.5%` (`5/5` S1 consolidations) post-patch 5-hop with `0.0%` stale traps** vs `0.0%` Dense / ReadOnly / Unfold (`57.5` vs `62.0` hot pages). `SmolLM2-1.7B`: `62.5%` 1-hop, `100%` cold audit, `0.0%` traps. **Honest gating boundary (`Qwen2.5-0.5B`):** 0-shot mirror contradiction gate failed (`0.0%` patch $\to$ `87.5%` old trap), causally mandating Mechanism A's low-confidence unfold fallback. |
| `llama.cpp-fold` C++ audit fixes (separate hold respected) | `llama.cpp-fold` (`fix/fold-kv-audit-hazards @ 76f11876c`) | Gemma3 SWA admission, batch-index uninitialized-slot fix, linear-position staleness fix (`K cos = 1.000000`) | Pushed on separate fix branch; `fold-kv @ df1494949` untouched per deployment hold. |

---

## 7. Architectural Boundary for Optional Parallel `Weld #2` (Strictly Stateless Removable I/O Shell)

If a human-demo front end later wraps a small frozen language reader (`SmolLM2-1.7B` / `Qwen2.5-3B` via `coherence_llm.living`) alongside `coherence-core`, the following hard architectural wall is non-negotiable:

1. **Zero persistent state inside the frozen reader:** Every session begins with a clean KV state (`dK/dt = 0` inside the shell). All persistent cross-session coupling plasticity (`dK/dt ≠ 0`), sleep consolidation, provenance lineage, contradiction patching, and cold-audit storage reside **strictly inside `coherence-core` (`U10`/`U10.1`)**.
2. **Zero agency or write authority inside the shell:** The frozen reader acts strictly as a stateless, removable surface transducer (natural language $\leftrightarrow$ structured geometric cues/queries). All consolidation, patch/unfold, and epistemic hold decisions are adjudicated strictly by `coherence-core`'s Lean-exported integer decision rim.
3. **Separated benchmarking & unplugging path:** Every benchmark must score pure-physics core deduction separately from surface phrasing so the external shell can be unplugged cleanly as pure-physics `LANGUAGE-4` matures.
