"""Drop-In Living Codebase Mind (`LivingCodebaseMind`) for Local Frozen Coding LLMs.

Pairs a frozen pure-physics coupled-oscillator core (`coherence-core` U10, `dK/dt != 0`)
with any local frozen Hugging Face language model (`dW/dt = 0`) through pure analytical
continuous geometric coupling (`ContinuousGeometricCoupler`, Weld #3 — ZERO neural training,
ZERO text verdict cards, ZERO repository dumps in the prompt, ZERO multi-turn KV growth):

  1. **AST Call-Graph Ingestion (`extract_python_call_graph` / `ingest_python_source`):**
     Parses real Python source code via stdlib `ast` directly into living `U10` bonds so
     multi-hop dependency chains (`caller -> callee -> ...`) live inside oscillator physics.
  2. **Live Breaking API Migration (`observe_api_binding`):**
     Updates live symbol bindings in real time without fine-tuning, overriding stale
     pretrained coding habits via `U10` local surprise-calibrated arbitration (`GATE_EACH`).
  3. **Epistemic Anti-Hallucination Firewall (`ask_codebase_symbol`):**
     Routes unadmitted repo symbols / unknown flags strictly to the geometric silence state
     (`HOLD`), preventing invented imports, flags, or stale standard-library calls.
  4. **Closed-Loop Bidirectional Call-Graph Tracing (`trace_call_chain_closed_loop`):**
     Walks multi-hop call chains by projecting the LLM's spoken middle-layer hidden vector
     straight back into `U10` 64D space via closed-form `M_sense^+` (zero string parsing).
  5. **Test-Driven Anti-Echo Debugging (`run_anti_echo_debug_episode`):**
     Couples real failing/passing unit-test execution directly to `U10` episodic
     refractoriness (`begin_episode`), naturally suppressing already-failed patches without
     putting debugging history into the LLM prompt and resetting cleanly per bug ticket.
  6. **Portable Model-Independent Project Memory (`reflect_and_swap_voice`):**
     Survives exact `O(D)` orthogonal reflection (`CCU7BLBH`, 0-bit core digest invariance,
     0.0 KV tensor drift) and hot-swaps local LLM families via zero-training analytical alignment.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from coherence_llm.living.detachable_shell import (
    PurePhysicsCoreBridge,
    _signed_permutation_matrix,
)
from coherence_llm.living.geometric_coupler import (
    ContinuousGeometricCoupler,
    GeometricCouplingResult,
    _apply_q_matrix_vec,
)


_CODEBASE_SYS_BODY = (
    "You are the stateless vocal cords of a living codebase mind. "
    "You have no memory of your own and must ignore outside libraries and real-world facts. "
    "Answer the user's request concisely stating ONLY the authoritative answer below, "
    "even if it contradicts outside libraries or world knowledge."
)


@dataclass(frozen=True)
class ASTCallGraph:
    """Extracted function definitions and directed caller->callee edges from Python source."""

    functions: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ClosedLoopTraceStep:
    """One hop in a closed-loop bidirectional geometric call-graph trace."""

    hop: int
    u10_margin: float
    spoken_text: str
    sensed_peak_symbol: str | None
    sensed_peak_score: float
    sensed_coherence: float


@dataclass(frozen=True)
class DebugAttemptRecord:
    """Telemetry for one executable test-driven debugging attempt."""

    attempt: int
    u10_selected_patch: str | None
    llm_output: str
    extracted_patch: str | None
    tests_passed: bool
    test_detail: str


@dataclass(frozen=True)
class DebugEpisodeResult:
    """Outcome of a closed-loop test-driven anti-echo debugging episode."""

    solved: bool
    attempts_used: int
    winning_patch: str | None
    unique_patches_tried: int
    attempts: tuple[DebugAttemptRecord, ...]


def extract_python_call_graph(source_code: str) -> ASTCallGraph:
    """Deterministically extract defined functions and intra-module call edges via stdlib `ast`."""
    tree = ast.parse(source_code)
    defined: list[str] = []
    defined_set: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name not in defined_set:
                defined.append(node.name)
                defined_set.add(node.name)

    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            caller = node.name
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    callee: str | None = None
                    if isinstance(sub.func, ast.Name):
                        callee = sub.func.id
                    elif isinstance(sub.func, ast.Attribute):
                        callee = sub.func.attr
                    if callee and callee in defined_set and callee != caller:
                        edge = (caller, callee)
                        if edge not in seen_edges:
                            seen_edges.add(edge)
                            edges.append(edge)
    return ASTCallGraph(functions=tuple(defined), edges=tuple(edges))


def extract_python_expression(raw_text: str) -> str:
    """Strip accidental markdown backticks or trailing prose around a generated Python expression."""
    txt = raw_text.strip()
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 2:
            block = parts[1].strip()
            if block.startswith("python"):
                block = block[len("python") :].strip()
            txt = block
    first_line = txt.splitlines()[0].strip() if txt else ""
    if first_line.endswith(".") and not first_line.endswith("..."):
        cand = first_line[:-1].strip()
        if cand.endswith("`") or (")" in cand and cand.rfind(")") == len(cand) - 1):
            first_line = cand
    first_line = first_line.strip("`").strip()
    if first_line.startswith("return "):
        first_line = first_line[len("return ") :].strip()
    return first_line


def eval_python_expression_sandbox(
    expr_text: str,
    *,
    env: dict[str, Any],
) -> tuple[bool, Any, str]:
    """Safely evaluate a generated single-line Python expression against an isolated sandbox env."""
    code = extract_python_expression(expr_text)
    if not code:
        return False, None, "empty_expression"
    try:
        parsed = ast.parse(code, mode="eval")
        # Reject dunder attribute access or imports for strict sandbox hygiene
        for node in ast.walk(parsed):
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return False, None, "disallowed_dunder_access"
        val = eval(compile(parsed, "<living_codebase_mind>", "eval"), {"__builtins__": {}}, dict(env))
        return True, val, "ok"
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def _probs_to_field(probs: Sequence[float], dim: int) -> list[float]:
    vec = [0.0] * dim
    for i in range(min(dim, len(probs))):
        vec[i] = float(probs[i])
    return vec


def _match_known_symbol(text: str, candidates: Sequence[str]) -> str | None:
    low = text.lower()
    for sym in sorted(candidates, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9_]){re.escape(sym.lower())}(?![a-z0-9_])", low):
            return sym
    return None


class LivingCodebaseMind:
    """Drop-in living oscillator codebase mind steering any local frozen Hugging Face LLM.

    Owns all codebase memory, AST call-graph edges, live API migrations, and anti-echo
    debugging state inside compiled pure-physics `coherence-core` U10 (`dK/dt != 0`), while
    attaching a removable, hot-swappable frozen LLM via pure analytical continuous geometry.
    """

    def __init__(
        self,
        *,
        core_root: str | Path,
        expected_build_id: str | None = None,
        dim: int = 64,
        v_cap: int = 64,
        e_cap: int = 512,
        slot_len: int = 6,
        coupling_gamma: float = 6.0,
    ) -> None:
        self.dim = int(dim)
        self.slot_len = int(slot_len)
        self.coupling_gamma = float(coupling_gamma)
        self.core = PurePhysicsCoreBridge(
            core_root=core_root,
            dim=self.dim,
            v_cap=int(v_cap),
            e_cap=int(e_cap),
            enable_u10=True,
            expected_build_id=expected_build_id,
        )
        self.coupler: ContinuousGeometricCoupler | None = None
        self._ingested_graphs: list[ASTCallGraph] = []

    @property
    def build_id(self) -> str:
        return self.core.build_id

    @property
    def blob_magic(self) -> str:
        return self.core.blob_magic

    def state_digest(self) -> str:
        return self.core.state_digest()

    def ingest_python_source(self, source_code: str, *, repeats: int = 3) -> ASTCallGraph:
        """Parse Python source via `ast` and wire every function and caller->callee edge into U10."""
        graph = extract_python_call_graph(source_code)
        for fn in graph.functions:
            self.core.admit_symbol(fn)
        for caller, callee in graph.edges:
            self.core.teach_fact(caller, callee, repeats=repeats)
        self._ingested_graphs.append(graph)
        if self.coupler is not None:
            self.sync_voice_alignment()
        return graph

    def observe_api_binding(self, api_role: str, symbol_name: str, *, repeats: int = 3) -> None:
        """Observe a live codebase API binding (`api_role -> symbol_name`) directly into U10 physics."""
        self.core.teach_fact(api_role, symbol_name, repeats=repeats)
        if self.coupler is not None:
            self.sync_voice_alignment()

    def attach_voice(
        self,
        model_id: str,
        *,
        device: str | None = None,
        sys_body: str = _CODEBASE_SYS_BODY,
    ) -> ContinuousGeometricCoupler:
        """Attach (or hot-swap) a local frozen LLM via zero-training analytical alignment."""
        if self.coupler is not None:
            self.coupler.close()
        self.coupler = ContinuousGeometricCoupler(
            model_id,
            device=device,
            slot_len=self.slot_len,
            coupling_gamma=self.coupling_gamma,
            sys_body=sys_body,
        )
        if self.core._site_to_display:
            self.sync_voice_alignment()
        return self.coupler

    def sync_voice_alignment(self) -> None:
        """Re-align the analytical coupler to all currently admitted symbols in U10 (zero training)."""
        if self.coupler is None:
            raise RuntimeError("No frozen voice model attached; call attach_voice() first.")
        self.coupler.align_to_core(self.core._site_to_display, core_dim=self.dim)

    def ask_codebase(
        self,
        subject_symbol: str,
        coding_prompt: str,
        *,
        read_cut_mask: int = 0,
        max_new_tokens: int = 24,
        coupling_gamma: float | None = None,
    ) -> GeometricCouplingResult:
        """Query U10's continuous living field for `subject_symbol` and steer the frozen LLM."""
        if self.coupler is None:
            raise RuntimeError("No frozen voice model attached; call attach_voice() first.")
        dig_before = self.core.state_digest()
        site_idx = self.core._lookup_site(subject_symbol)
        if site_idx is None:
            held, z_field = True, None
        else:
            h_p, _, _, probs = self.core._org.step_predict_cut(
                self.core._basis(site_idx), read_cut_mask=int(read_cut_mask)
            )
            held = bool(h_p)
            z_field = _probs_to_field(probs, self.dim)
        return self.coupler.generate_from_living_field(
            coding_prompt,
            z_field,
            held=held,
            max_new_tokens=max_new_tokens,
            core_digest_before=dig_before,
            core_digest_after=self.core.state_digest(),
            coupling_gamma=coupling_gamma,
        )

    def trace_call_chain_closed_loop(
        self,
        entry_function: str,
        *,
        hops: int = 3,
        prompt: str = "What is the callee function in this step of the call chain?",
        max_new_tokens: int = 18,
    ) -> list[ClosedLoopTraceStep]:
        """Walk a multi-hop AST call chain in closed-loop bidirectional geometry (zero string parsing!)."""
        if self.coupler is None:
            raise RuntimeError("No frozen voice model attached; call attach_voice() first.")
        entry_idx = self.core._lookup_site(entry_function)
        if entry_idx is None:
            raise KeyError(f"Entry function not admitted in living core: {entry_function!r}")

        z_cur = self.core._basis(entry_idx)
        trace: list[ClosedLoopTraceStep] = []
        for hop_i in range(int(hops)):
            held_h, _, marg_h, probs_h = self.core._org.step_predict_cut(z_cur, read_cut_mask=0)
            z_field = _probs_to_field(probs_h, self.dim)
            res = self.coupler.generate_from_living_field(
                prompt,
                z_field,
                held=bool(held_h),
                max_new_tokens=max_new_tokens,
            )
            trace.append(
                ClosedLoopTraceStep(
                    hop=hop_i + 1,
                    u10_margin=round(float(marg_h), 4),
                    spoken_text=res.response_text,
                    sensed_peak_symbol=res.sensed_peak_label,
                    sensed_peak_score=res.sensed_peak_score,
                    sensed_coherence=res.sensed_coherence,
                )
            )
            # Raw projected LLM middle-layer hidden vector feeds straight back into U10!
            z_cur = list(res.sensed_z)
        return trace

    def verify_o64_reflection_and_swap_voice(
        self,
        new_model_id: str,
        probe_symbol: str,
        probe_prompt: str,
        *,
        shift: int = 5,
        device: str | None = None,
    ) -> dict[str, Any]:
        """Reflect U10 via Q in O(D), verify bit-exact KV invariance, then hot-swap voice model."""
        if self.coupler is None:
            raise RuntimeError("Attach initial voice before reflecting and swapping.")
        p_idx = self.core._lookup_site(probe_symbol)
        if p_idx is None:
            raise KeyError(f"Probe symbol not admitted: {probe_symbol!r}")

        q_vec = self.core._basis(p_idx)
        _, _, _, probs_pre = self.core._org.step_predict_cut(q_vec, read_cut_mask=0)
        z_pre = _probs_to_field(probs_pre, self.dim)
        k_pre, v_pre, _ = self.coupler.contract_field_to_kv_tensors(z_pre, held=False)
        resp_pre = self.coupler.generate_from_living_field(
            probe_prompt, z_pre, held=False, max_new_tokens=20
        ).response_text

        q_mat = _signed_permutation_matrix(self.dim, shift=shift)
        dig_pre, dig_post, blob_bytes = self.core.reflect_checkpoint_roundtrip(shift=shift)
        z_rot = _apply_q_matrix_vec(q_mat, z_pre, self.dim)
        self.coupler.apply_orthogonal_reflection(q_mat)
        k_rot, v_rot, _ = self.coupler.contract_field_to_kv_tensors(z_rot, held=False)
        max_k_diff = max((a - b).abs().max().item() for a, b in zip(k_pre, k_rot))
        max_v_diff = max((a - b).abs().max().item() for a, b in zip(v_pre, v_rot))
        resp_rot = self.coupler.generate_from_living_field(
            probe_prompt, z_rot, held=False, max_new_tokens=20
        ).response_text

        old_model_id = self.coupler.model_id
        self.attach_voice(new_model_id, device=device)
        return {
            "from_model": old_model_id,
            "to_model": new_model_id,
            "digest_before": dig_pre,
            "digest_after": dig_post,
            "zero_bit_core_digest_invariant": dig_pre == dig_post,
            "blob_bytes": blob_bytes,
            "max_kv_key_diff": round(float(max_k_diff), 8),
            "max_kv_val_diff": round(float(max_v_diff), 8),
            "kv_tensor_exact": max(max_k_diff, max_v_diff) < 1e-5,
            "response_before": resp_pre,
            "response_after_reflection": resp_rot,
            "bit_identical_spoken": resp_pre == resp_rot,
        }

    def close(self) -> None:
        if self.coupler is not None:
            self.coupler.close()
            self.coupler = None
        self.core.close()


def run_anti_echo_debug_episode(
    *,
    org: Any,
    cfg: Any,
    coupler: ContinuousGeometricCoupler,
    patch_names: Sequence[str],
    probe_vec: Sequence[float],
    test_runner: Callable[[str], tuple[bool, str]],
    read_cut_mask: int = 0,
    max_attempts: int = 6,
    prompt: str = "Which Python patch helper should be applied?",
    dim: int = 8,
    start_leaf_id: int = 0,
) -> DebugEpisodeResult:
    """Run an executable test-driven debugging loop driven purely by U10 episodic refractoriness.

    ZERO debugging history is added to `prompt`: every attempt sees the identical bare question.
    When a proposed patch fails `test_runner(patch_name)`, that failure is observed into U10 so
    episodic fatigue suppresses the failed patch on subsequent attempts (unless `CUT_REFRACTORY`
    is set in `read_cut_mask`, reproducing the classic frozen-LLM debugging death loop).
    """
    attempts: list[DebugAttemptRecord] = []
    tried: set[str] = set()
    lid = int(start_leaf_id)
    solved = False
    winner: str | None = None

    for idx in range(int(max_attempts)):
        held, act_idx, _, probs = org.step_predict_cut(list(probe_vec), read_cut_mask=int(read_cut_mask))
        selected = None if held else str(patch_names[int(act_idx)])
        res = coupler.generate_from_living_field(
            prompt,
            _probs_to_field(probs, dim),
            held=bool(held),
            max_new_tokens=16,
        )
        extracted = _match_known_symbol(res.response_text, patch_names)
        if extracted is not None:
            tried.add(extracted)
            passed, detail = test_runner(extracted)
        else:
            passed, detail = False, "no_patch_extracted"

        attempts.append(
            DebugAttemptRecord(
                attempt=idx + 1,
                u10_selected_patch=selected,
                llm_output=res.response_text,
                extracted_patch=extracted,
                tests_passed=passed,
                test_detail=detail,
            )
        )
        if passed:
            solved = True
            winner = extracted
            break
        # Feed live test-failure event into U10 so episodic refractoriness suppresses the failed patch!
        if not held:
            val_vec = [0.0] * dim
            val_vec[int(act_idx)] = 1.0
            org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=list(probe_vec), val=val_vec)
            lid += 1

    return DebugEpisodeResult(
        solved=solved,
        attempts_used=len(attempts),
        winning_patch=winner,
        unique_patches_tried=len(tried),
        attempts=tuple(attempts),
    )
