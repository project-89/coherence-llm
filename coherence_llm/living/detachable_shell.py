"""Strictly Stateless, Detachable Language Shell (Weld #2) for Pure-Physics Living Mind Cores.

Enforces the hard architectural wall between pure-physics coupled-oscillator cognition
(`dK/dt != 0`, zero neural networks in the substrate) and a removable, hot-swappable
natural-language I/O shell (`dK/dt = 0`, zero persistent state, zero memory writes,
zero agency decisions):

  1. **Stateless Ear (`parse_utterance`):** Maps ONE isolated natural-language utterance
     into a structured `CoreIntent` (`TEACH | ASK | PLAN | CONTEXT`) with ZERO conversation
     history and ZERO access to core memory.
  2. **Authoritative Pure-Physics Core (`PurePhysicsU9Bridge` / `PurePhysicsCLRCore`):**
     Owns 100% of persistent living couplings (`dK/dt != 0`), episodic archive, situation
     disambiguation, multi-hop wave planning (`cc_u7_look_ahead`), epistemic `HOLD`
     abstention (`leastLead`), orthogonal frame reflection (`save_reflected` /
     `wake_reflected`), and cryptographic state digest (`state_digest`).
  3. **Stateless Mouth (`verbalize_verdict`):** Receives ONLY the single current question
     and the core's authoritative `CoreVerdict`, translating the core's verdict (including
     counterfactual assertions and `HOLD` abstentions) into fluent natural English without
     ever overriding the core with pretrained weights.
  4. **Unplugged Baseline (`UnpluggedSymbolicShell`):** Zero-LLM deterministic symbolic
     interface proving that the pure-physics core operates identically with no language
     shell attached, and survives mid-life shell detach, orthogonal checkpoint reflection,
     and cross-family shell hot-swaps with 0-bit core state drift.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from coherence_llm.living.kernels import CLR_ETA_DEFAULT, CLR_K_MAX, CLR_R, clr_step


# ==============================================================================
# STRUCTURED BOUNDARY CONTRACTS (EAR -> CORE -> MOUTH)
# ==============================================================================


@dataclass(frozen=True)
class CoreIntent:
    """Stateless structured intent emitted by the Ear from a single user utterance."""

    intent: str  # "TEACH" | "ASK" | "PLAN" | "CONTEXT" | "UNKNOWN"
    subject: str | None = None
    obj: str | None = None
    start: str | None = None
    goal: str | None = None
    situation: str | None = None
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "subject": self.subject,
            "object": self.obj,
            "start": self.start,
            "goal": self.goal,
            "situation": self.situation,
        }


@dataclass(frozen=True)
class CoreVerdict:
    """Authoritative verdict emitted exclusively by the pure-physics Living Mind core."""

    act: str  # "LEARNED" | "ASSERT" | "PATH" | "HOLD" | "CONTEXT_SET"
    held: bool
    core_backend: str
    state_digest: str
    query_subject: str | None = None
    answer: str | None = None
    path: tuple[str, ...] = ()
    margin: float = 0.0
    cut_mask: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "act": self.act,
            "held": self.held,
            "core_backend": self.core_backend,
            "state_digest": self.state_digest,
            "query_subject": self.query_subject,
            "answer": self.answer,
            "path": list(self.path),
            "margin": round(float(self.margin), 6),
            "cut_mask": int(self.cut_mask),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ShellTurnRecord:
    """Separated Ear / Core / Mouth telemetry for one single stateless interaction turn."""

    turn_index: int
    shell_name: str
    user_text: str
    intent: CoreIntent
    verdict: CoreVerdict
    response_text: str
    digest_before: str
    digest_after: str
    ear_ms: float = 0.0
    core_ms: float = 0.0
    mouth_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "shell_name": self.shell_name,
            "user_text": self.user_text,
            "intent": self.intent.to_dict(),
            "verdict": self.verdict.to_dict(),
            "response_text": self.response_text,
            "digest_before": self.digest_before,
            "digest_after": self.digest_after,
            "ear_ms": round(self.ear_ms, 2),
            "core_ms": round(self.core_ms, 2),
            "mouth_ms": round(self.mouth_ms, 2),
        }


@dataclass(frozen=True)
class ProseTurnRecord:
    """Separated Ear / Core / Mouth telemetry for a messy open-form multi-event turn."""

    turn_index: int
    shell_name: str
    user_text: str
    intents: tuple[CoreIntent, ...]
    verdicts: tuple[CoreVerdict, ...]
    response_text: str
    digest_before: str
    digest_after: str
    ear_ms: float = 0.0
    core_ms: float = 0.0
    mouth_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "shell_name": self.shell_name,
            "user_text": self.user_text,
            "intents": [i.to_dict() for i in self.intents],
            "verdicts": [v.to_dict() for v in self.verdicts],
            "response_text": self.response_text,
            "digest_before": self.digest_before,
            "digest_after": self.digest_after,
            "zero_bit_unchanged": self.digest_before == self.digest_after,
            "ear_ms": round(self.ear_ms, 2),
            "core_ms": round(self.core_ms, 2),
            "mouth_ms": round(self.mouth_ms, 2),
        }


# ==============================================================================
# PURE-PHYSICS CORE INTERFACE + CERTIFIED COMPILED U9 BRIDGE + PURE-CLR FALLBACK
# ==============================================================================


class PurePhysicsCore(Protocol):
    """Protocol satisfied by any pure-physics Living Mind core docked to a detachable shell."""

    @property
    def backend_name(self) -> str: ...

    def state_digest(self) -> str: ...

    def admit_symbol(self, label: str) -> int: ...

    def teach_fact(self, subject: str, obj: str, *, repeats: int = 3) -> CoreVerdict: ...

    def set_context(self, situation: str) -> CoreVerdict: ...

    def ask_fact(self, subject: str, *, read_cut_mask: int = 0) -> CoreVerdict: ...

    def plan_path(self, start: str, goal: str, *, read_cut_mask: int = 0) -> CoreVerdict: ...


_LEADING_ARTICLE_RE = re.compile(
    r"^(?:the|a|an|dr\.?|captain|curator|pilot|archivist|engineer|scout|botanist|station|terminal|sensor|relay|artifact|unit)\s+",
    flags=re.IGNORECASE,
)


def _norm_label(label: str) -> str:
    s = re.sub(r"\s+", " ", label.strip()).lower()
    # Deterministic surface cleanup (strip leading articles/titles only; zero NN embeddings)
    prev = None
    while s != prev:
        prev = s
        s = _LEADING_ARTICLE_RE.sub("", s).strip()
    return s


def _signed_permutation_matrix(dim: int, *, shift: int = 1) -> list[float]:
    """Exact orthogonal matrix Q in O(dim) (signed cyclic shift, exact round-trip in U9)."""
    mat = [0.0] * (dim * dim)
    for i in range(dim):
        j = (i + shift) % dim
        sign = -1.0 if (i % 2 == 1) else 1.0
        mat[i * dim + j] = sign
    return mat


def _load_u7_binding(py_dir: Path) -> Any:
    """Load `coherence_u7.py` isolated by resolved path so U9 and U10 bindings never collide."""
    mod_path = (py_dir / "coherence_u7.py").resolve()
    key = "coherence_u7_" + hashlib.sha256(str(mod_path).encode("utf-8")).hexdigest()[:12]
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load binding spec from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


class PurePhysicsU9Bridge:
    """Bridge to certified compiled pure-physics `coherence-core` U9 / U10 (`libcoherence_ffi`).

    All memory, bond learning (`dK/dt != 0`), situation disambiguation, multi-hop wave
    planning (`cc_u7_look_ahead`), epistemic HOLD gating (`leastLead`), orthogonal frame
    reflection (`save_reflected` / `wake_reflected`), cryptographic `state_digest()`, and
    (when `enable_u10=True`) U10 gyrotropic precession/transport, episodic refractoriness,
    local surprise-calibrated arbitration, and signed role binding execute exclusively
    inside compiled Rust FFI — zero neural networks, zero Python organism math.
    """

    def __init__(
        self,
        *,
        core_root: str | Path | None = None,
        dim: int = 64,
        v_cap: int = 64,
        e_cap: int = 512,
        cold_cap: int = 256,
        lifetime: int = 9101,
        eta: float = 0.5,
        coordination: float = 10.0,
        beta: float = 8.0,
        hold_margin: float = 0.01,
        alpha_ctx: float = 0.25,
        roles: int = 0,
        initial_edge_k_grid: int = 250_000_000,
        enable_u10: bool = False,
        u10_write_cuts: int = 0,
        expected_build_id: str | None = None,
    ) -> None:
        root_env = (
            os.environ.get("COHERENCE_CORE_U10_ROOT") if enable_u10 else None
        ) or os.environ.get("COHERENCE_CORE_U9_ROOT")
        root = Path(core_root) if core_root is not None else (Path(root_env) if root_env else None)
        if root is None or not root.is_dir():
            raise FileNotFoundError(
                "Certified core_root directory is required (pass core_root=... or set COHERENCE_CORE_U10_ROOT / COHERENCE_CORE_U9_ROOT)."
            )
        py_dir = root / "python"
        lib_path = root / "target" / "release" / "libcoherence_ffi.dylib"
        if not lib_path.is_file():
            lib_path = root / "target" / "release" / "libcoherence_ffi.so"
        if not (py_dir / "coherence_u7.py").is_file() or not lib_path.is_file():
            raise FileNotFoundError(f"Missing python binding or compiled shared library under {root}")

        u7 = _load_u7_binding(py_dir)

        self._u7 = u7
        self._lib_path = lib_path
        self._lib = u7.load_library(lib_path)
        self._build_id = u7.build_id(self._lib)
        if expected_build_id is not None and self._build_id != expected_build_id:
            raise RuntimeError(f"Core build_id mismatch: {self._build_id} != {expected_build_id}")
        self._u10_enabled = bool(enable_u10)
        self._u10_write_cuts = int(u10_write_cuts)
        self._dim = int(dim)
        self._v_cap = int(v_cap)
        self._lifetime = int(lifetime)
        self._initial_edge_k_grid = int(initial_edge_k_grid)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="u10-shell-" if enable_u10 else "u9-shell-")
        self._custody_path = Path(self._tmpdir.name) / "core_custody"

        cfg = u7.ConfigC()
        cfg.lifetime = self._lifetime
        cfg.dim = self._dim
        cfg.v_cap = self._v_cap
        cfg.e_cap = int(e_cap)
        cfg.sink_cap = 0
        cfg.cold_cap = int(cold_cap)
        cfg.ledger_cap = 2048
        cfg.birth_mode = 0
        cfg.freeze_at_wake = 0
        cfg.controls_enabled = 1
        cfg.eta = float(eta)
        cfg.coordination = float(coordination)
        cfg.eta_a = 0.125
        cfg.damping = 0.015
        cfg.lambda_a = 0.25
        cfg.beta = float(beta)
        cfg.hold_margin = float(hold_margin)
        cfg.noise_floor = 1e-6
        cfg.unadmitted_reserve = 0.05
        cfg.alpha_ctx = float(alpha_ctx)
        cfg.burg_alpha = 0.05
        cfg.kappa_surprise = 2.0
        cfg.g_min = 0.15
        cfg.eta_slow = 0.1
        cfg.bell_h = 1.0
        cfg.route_write = 0
        cfg.route_read = 0
        cfg.hold_states = 0
        cfg.slow_bank = 0
        cfg.roles = int(roles)
        cfg.limits = u7.DoseC(
            work=500_000,
            energy=500_000,
            probes=5_000,
            ripples=5_000,
            retries=5_000,
            restarts=256,
            replay=50_000,
            questions=5_000,
            output_bytes=500_000,
            prob_bytes=5_000_000,
        )
        self._org = u7.OrganismU7.create(
            cfg, self._custody_path, expected_build_id=self._build_id, lib_path=self._lib_path
        )
        if self._u10_enabled:
            if not hasattr(self._org, "enable_u10"):
                self.close()
                raise RuntimeError(f"Loaded core at {root} does not support U10 (enable_u10 missing).")
            self._org.enable_u10(self._u10_write_cuts)

        # Pure lexicon bijection (label <-> orthogonal site index & symbol ID); NO facts stored here!
        self._label_to_site: dict[str, int] = {}
        self._site_to_display: dict[int, str] = {}
        self._symbol_to_display: dict[int, str] = {}
        self._opened_edges: set[tuple[int, int]] = set()
        self._leaf_id: int = 0
        self._symbol_base: int = 1000

    @property
    def backend_name(self) -> str:
        tag = "coherence-core-u10" if self._u10_enabled else "coherence-core-u9"
        return f"{tag}:{self._build_id[:12]}"

    @property
    def u10_enabled(self) -> bool:
        return self._u10_enabled

    @property
    def blob_magic(self) -> str:
        return bytes(getattr(self._u7, "BLOB_MAGIC", b"")).decode("ascii", errors="replace")

    @property
    def build_id(self) -> str:
        return self._build_id

    @property
    def cut_full_living(self) -> int:
        return int(self._u7.CC_U7_CUT_FULL_LIVING)

    @property
    def cut_situation(self) -> int:
        return int(self._u7.CC_U7_CUT_SITUATION)

    @property
    def cut_role(self) -> int:
        return int(self._u7.CC_U7_CUT_ROLE)

    @property
    def cut_arbitration(self) -> int:
        return int(self._u7.CC_U7_CUT_ARBITRATION)

    @property
    def cut_gate_open(self) -> int:
        return int(self._u7.CC_U7_CUT_GATE_OPEN)

    @property
    def cut_gate_each(self) -> int:
        return int(self._u7.CC_U7_CUT_GATE_EACH)

    @property
    def cut_low_floor(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_LOW_FLOOR", 1 << 25))

    @property
    def cut_innovation(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_INNOVATION", 1 << 26))

    @property
    def cut_calibration(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_CALIBRATION", 1 << 27))

    @property
    def cut_precession(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_PRECESSION", 1 << 28))

    @property
    def cut_transport(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_TRANSPORT", 1 << 29))

    @property
    def cut_refractory(self) -> int:
        return int(getattr(self._u7, "CC_U7_CUT_REFRACTORY", 1 << 30))

    @property
    def cut_manifold_prior(self) -> int:
        return int(self._u7.CC_U7_CUT_MANIFOLD_PRIOR)

    def begin_episode(self, half_lives: int = 0) -> None:
        """Enable or reset U10 fast episodic refractoriness (explicit write on live U10 handle)."""
        if not hasattr(self._org, "begin_episode"):
            raise RuntimeError("Loaded core does not support U10 begin_episode.")
        self._org.begin_episode(int(half_lives))

    def free_capital(self) -> float:
        return float(self._org.free_capital())

    def _basis(self, site_idx: int) -> list[float]:
        v = [0.0] * self._dim
        v[site_idx] = 1.0
        return v

    def state_digest(self) -> str:
        return str(self._org.state_digest())

    def admit_symbol(self, label: str) -> int:
        """Admit a symbol into U9's orthogonal site manifold if not already present."""
        key = _norm_label(label)
        if key in self._label_to_site:
            return self._label_to_site[key]
        if len(self._label_to_site) >= self._dim:
            raise RuntimeError(f"U9 site capacity exhausted ({self._dim})")
        next_idx = len(self._label_to_site)
        sym_id = self._symbol_base + next_idx
        site_idx = self._org.admit_site(sym_id, self._basis(next_idx))
        self._label_to_site[key] = site_idx
        self._site_to_display[site_idx] = label.strip()
        self._symbol_to_display[sym_id] = label.strip()
        return site_idx

    def _lookup_site(self, label: str) -> int | None:
        key = _norm_label(label)
        if key in self._label_to_site:
            return self._label_to_site[key]
        # Clean token-level containment match only when uniquely matching one admitted site
        matches = [
            site_idx
            for k, site_idx in self._label_to_site.items()
            if (k in key or key in k) and min(len(k), len(key)) >= 3
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def _ensure_edge(self, i: int, j: int) -> None:
        if i == j:
            return
        edge_key = (i, j) if i < j else (j, i)
        if edge_key not in self._opened_edges:
            self._org.add_edge(edge_key[0], edge_key[1], self._initial_edge_k_grid)
            self._opened_edges.add(edge_key)

    def teach_fact(self, subject: str, obj: str, *, repeats: int = 3) -> CoreVerdict:
        """Teach a lived directional observation `(subject -> obj)` into compiled U9 physics."""
        i = self.admit_symbol(subject)
        j = self.admit_symbol(obj)
        self._ensure_edge(i, j)
        last_margin = 0.0
        for _ in range(max(1, int(repeats))):
            step_out, _ = self._org.step_observe(
                lifetime=self._lifetime,
                leaf_id=self._leaf_id,
                key=self._basis(i),
                val=self._basis(j),
            )
            self._leaf_id += 1
            last_margin = float(step_out.margin)
        return CoreVerdict(
            act="LEARNED",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._site_to_display[i],
            answer=self._site_to_display[j],
            margin=last_margin,
            detail=f"observed {self._site_to_display[i]} -> {self._site_to_display[j]} ({repeats}x)",
        )

    def set_context(self, situation: str) -> CoreVerdict:
        """Observe a situation marker in U9's episodic stream for context-dependent disambiguation."""
        s = self.admit_symbol(situation)
        step_out, _ = self._org.step_observe(
            lifetime=self._lifetime,
            leaf_id=self._leaf_id,
            key=self._basis(s),
            val=self._basis(s),
        )
        self._leaf_id += 1
        return CoreVerdict(
            act="CONTEXT_SET",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._site_to_display[s],
            answer=self._site_to_display[s],
            margin=float(step_out.margin),
            detail=f"situation={self._site_to_display[s]}",
        )

    def ask_fact(self, subject: str, *, read_cut_mask: int = 0) -> CoreVerdict:
        """Read-only 0-bit digest-invariant recall from compiled U9 (`step_predict_cut`)."""
        dig = self.state_digest()
        site_idx = self._lookup_site(subject)
        if site_idx is None:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=subject.strip(),
                answer=None,
                margin=0.0,
                cut_mask=read_cut_mask,
                detail="unadmitted_subject",
            )
        held, action_sym, margin, _ = self._org.step_predict_cut(
            self._basis(site_idx), read_cut_mask=int(read_cut_mask)
        )
        if held or action_sym not in self._symbol_to_display:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=self.state_digest(),
                query_subject=self._site_to_display[site_idx],
                answer=None,
                margin=float(margin),
                cut_mask=int(read_cut_mask),
                detail="u9_epistemic_hold",
            )
        return CoreVerdict(
            act="ASSERT",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._site_to_display[site_idx],
            answer=self._symbol_to_display[action_sym],
            margin=float(margin),
            cut_mask=int(read_cut_mask),
            detail="u9_living_assert",
        )

    def plan_path(self, start: str, goal: str, *, read_cut_mask: int = 0) -> CoreVerdict:
        """Read-only 0-bit digest-invariant multi-hop wave planning via compiled `cc_u7_look_ahead`."""
        dig = self.state_digest()
        s_idx = self._lookup_site(start)
        g_idx = self._lookup_site(goal)
        if s_idx is None or g_idx is None:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=f"{start.strip()} -> {goal.strip()}",
                answer=None,
                path=(),
                margin=0.0,
                cut_mask=int(read_cut_mask),
                detail="unadmitted_endpoint",
            )
        ahead, way = self._org.look_ahead(
            self._basis(s_idx), self._basis(g_idx), read_cut_mask=int(read_cut_mask)
        )
        if not ahead.found or ahead.held or not ahead.there or not way:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=self.state_digest(),
                query_subject=f"{self._site_to_display[s_idx]} -> {self._site_to_display[g_idx]}",
                answer=None,
                path=(),
                margin=0.0,
                cut_mask=int(read_cut_mask),
                detail=f"u9_lookahead_hold(found={ahead.found},held={ahead.held},there={ahead.there})",
            )
        full_way = tuple([self._site_to_display[s_idx]] + [self._site_to_display[w] for w in way])
        worth_margin = float(max(0, ahead.best - ahead.second)) / 1e9
        return CoreVerdict(
            act="PATH",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=f"{self._site_to_display[s_idx]} -> {self._site_to_display[g_idx]}",
            answer=" -> ".join(full_way),
            path=full_way,
            margin=worth_margin,
            cut_mask=int(read_cut_mask),
            detail=f"u9_lookahead_rounds={ahead.rounds}",
        )

    def reflect_checkpoint_roundtrip(self, *, shift: int = 3) -> tuple[str, str, int]:
        """Save and wake the live U9 organism through an orthogonal reflection Q in O(D).

        Returns `(digest_before, digest_after, blob_bytes)` proving exact 0-bit continuity
        across sleep/wake and orthogonal coordinate reflection.
        """
        q_mat = _signed_permutation_matrix(self._dim, shift=shift)
        digest_before = self.state_digest()
        entries, _ = self._org.books()
        blob = self._org.save_reflected(q_mat, reflect_mode=0)
        self._org = self._u7.OrganismU7.wake_reflected(
            blob,
            q_mat,
            decode_mode=1,
            expected_lifetime=self._lifetime,
            expected_ledger_head=entries,
            custody_path=self._custody_path,
            expected_build_id=self._build_id,
            lib_path=self._lib_path,
        )
        digest_after = self.state_digest()
        return digest_before, digest_after, len(blob)

    def close(self) -> None:
        if getattr(self, "_org", None) is not None:
            try:
                self._org.close()
            except Exception:
                pass
            self._org = None
        if getattr(self, "_tmpdir", None) is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


# Clean alias emphasizing support for both certified U9 and U10 compiled cores.
PurePhysicsCoreBridge = PurePhysicsU9Bridge


class PurePhysicsCLRCore:
    """Self-contained pure-Python CLR coupled-oscillator core fallback (zero external binary needed).

    Implements the same `PurePhysicsCore` interface using literal `Foundation/Rung0_Substrate/CLR.lean`
    `clr_step` coupling dynamics for unit testing when the compiled U9 dylib is unavailable.
    """

    def __init__(
        self,
        *,
        eta: float = CLR_ETA_DEFAULT,
        r: float = CLR_R,
        k_max: float = CLR_K_MAX,
        k_init: float = 0.8,
        hold_margin: float = 0.10,
    ) -> None:
        self._eta = float(eta)
        self._r = float(r)
        self._k_max = float(k_max)
        self._k_init = float(k_init)
        self._hold_margin = float(hold_margin)
        self._symbols: dict[str, str] = {}
        self._edges: dict[tuple[str, str], float] = {}
        self._context_edges: dict[tuple[str, str, str], float] = {}
        self._current_context: str | None = None

    @property
    def backend_name(self) -> str:
        return "pure-python-clr-core"

    def state_digest(self) -> str:
        payload = json.dumps(
            {
                "symbols": sorted(self._symbols.items()),
                "edges": [(k[0], k[1], round(v, 9)) for k, v in sorted(self._edges.items())],
                "ctx_edges": [
                    (k[0], k[1], k[2], round(v, 9)) for k, v in sorted(self._context_edges.items())
                ],
                "ctx": self._current_context,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def admit_symbol(self, label: str) -> int:
        key = _norm_label(label)
        if key not in self._symbols:
            self._symbols[key] = label.strip()
        return list(self._symbols.keys()).index(key)

    def teach_fact(self, subject: str, obj: str, *, repeats: int = 3) -> CoreVerdict:
        sk, ok = _norm_label(subject), _norm_label(obj)
        self.admit_symbol(subject)
        self.admit_symbol(obj)
        k_val = self._edges.get((sk, ok), self._k_init)
        for _ in range(max(1, int(repeats))):
            k_val = clr_step([k_val], [1.0], eta=self._eta, r=self._r, k_max=self._k_max)[0]
        self._edges[(sk, ok)] = k_val
        if self._current_context is not None:
            ck = self._context_edges.get((self._current_context, sk, ok), self._k_init)
            for _ in range(max(1, int(repeats))):
                ck = clr_step([ck], [1.0], eta=self._eta, r=self._r, k_max=self._k_max)[0]
            self._context_edges[(self._current_context, sk, ok)] = ck
        return CoreVerdict(
            act="LEARNED",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._symbols[sk],
            answer=self._symbols[ok],
            margin=k_val,
        )

    def set_context(self, situation: str) -> CoreVerdict:
        ck = _norm_label(situation)
        self.admit_symbol(situation)
        self._current_context = ck
        return CoreVerdict(
            act="CONTEXT_SET",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._symbols[ck],
            answer=self._symbols[ck],
        )

    def ask_fact(self, subject: str, *, read_cut_mask: int = 0) -> CoreVerdict:
        dig = self.state_digest()
        sk = _norm_label(subject)
        if read_cut_mask != 0 or sk not in self._symbols:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=subject.strip(),
                cut_mask=read_cut_mask,
            )
        cands: dict[str, float] = {}
        if self._current_context is not None:
            for (ctx, s, o), k in self._context_edges.items():
                if ctx == self._current_context and s == sk:
                    cands[o] = k
        if not cands:
            for (s, o), k in self._edges.items():
                if s == sk:
                    cands[o] = k
        if not cands:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=self._symbols[sk],
            )
        ranked = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0]))
        top_o, top_k = ranked[0]
        sec_k = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = (top_k - sec_k) / max(top_k, 1e-9)
        if margin < self._hold_margin:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=self._symbols[sk],
                margin=margin,
            )
        return CoreVerdict(
            act="ASSERT",
            held=False,
            core_backend=self.backend_name,
            state_digest=dig,
            query_subject=self._symbols[sk],
            answer=self._symbols[top_o],
            margin=margin,
        )

    def plan_path(self, start: str, goal: str, *, read_cut_mask: int = 0) -> CoreVerdict:
        dig = self.state_digest()
        sk, gk = _norm_label(start), _norm_label(goal)
        if read_cut_mask != 0 or sk not in self._symbols or gk not in self._symbols:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=f"{start.strip()} -> {goal.strip()}",
                cut_mask=read_cut_mask,
            )
        # Backward belief-wave propagation matching U9 look_ahead: worth <- max(worth, R(K)*worth_next)
        from coherence_llm.living.kernels import bessel_i0_i1_ratio

        worth: dict[str, float] = {n: (1.0 if n == gk else 0.0) for n in self._symbols}
        best_next: dict[str, str] = {}
        for _ in range(len(self._symbols)):
            changed = False
            for (u, v), k in self._edges.items():
                cand = bessel_i0_i1_ratio(k) * worth.get(v, 0.0)
                if cand > worth.get(u, 0.0) + 1e-12:
                    worth[u] = cand
                    best_next[u] = v
                    changed = True
            if not changed:
                break
        if worth.get(sk, 0.0) <= 0.0:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=f"{self._symbols[sk]} -> {self._symbols[gk]}",
            )
        way = [self._symbols[sk]]
        cur = sk
        seen = {sk}
        while cur != gk and cur in best_next:
            nxt = best_next[cur]
            if nxt in seen:
                break
            seen.add(nxt)
            way.append(self._symbols[nxt])
            cur = nxt
        if cur != gk:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=f"{self._symbols[sk]} -> {self._symbols[gk]}",
            )
        return CoreVerdict(
            act="PATH",
            held=False,
            core_backend=self.backend_name,
            state_digest=dig,
            query_subject=f"{self._symbols[sk]} -> {self._symbols[gk]}",
            answer=" -> ".join(way),
            path=tuple(way),
            margin=worth[sk],
        )


# ==============================================================================
# STATELESS DETACHABLE LANGUAGE SHELL BACKENDS (ZERO PERSISTENT STATE)
# ==============================================================================


class StatelessShellBackend(Protocol):
    """Protocol for any strictly stateless, removable Ear/Mouth shell."""

    @property
    def shell_name(self) -> str: ...

    def parse_utterance(self, user_text: str) -> CoreIntent: ...

    def verbalize_verdict(self, user_text: str, verdict: CoreVerdict) -> str: ...


class UnpluggedSymbolicShell:
    """Zero-LLM deterministic symbolic baseline (proves 100% core autonomy when unplugged)."""

    @property
    def shell_name(self) -> str:
        return "UNPLUGGED_SYMBOLIC"

    def parse_utterance(self, user_text: str) -> CoreIntent:
        s = user_text.strip()
        m_teach = re.match(r"^(?:TEACH|FACT)\s*:\s*(.+?)\s*->\s*(.+)$", s, flags=re.IGNORECASE)
        if m_teach:
            return CoreIntent("TEACH", subject=m_teach.group(1).strip(), obj=m_teach.group(2).strip(), raw_output=s)
        m_plan = re.match(r"^(?:PLAN|ROUTE)\s*:\s*(.+?)\s*->\s*(.+)$", s, flags=re.IGNORECASE)
        if m_plan:
            return CoreIntent("PLAN", start=m_plan.group(1).strip(), goal=m_plan.group(2).strip(), raw_output=s)
        m_ctx = re.match(r"^(?:CONTEXT|SITUATION)\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if m_ctx:
            return CoreIntent("CONTEXT", situation=m_ctx.group(1).strip(), raw_output=s)
        m_ask = re.match(r"^(?:ASK|QUERY)\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if m_ask:
            return CoreIntent("ASK", subject=m_ask.group(1).strip(), raw_output=s)
        return CoreIntent("UNKNOWN", raw_output=s)

    def verbalize_verdict(self, user_text: str, verdict: CoreVerdict) -> str:
        if verdict.act == "ASSERT":
            return f"ASSERT: {verdict.answer} (margin={verdict.margin:.3f})"
        if verdict.act == "PATH":
            return f"PATH: {' -> '.join(verdict.path)} (margin={verdict.margin:.3f})"
        if verdict.act == "LEARNED":
            return f"LEARNED: {verdict.query_subject} -> {verdict.answer}"
        if verdict.act == "CONTEXT_SET":
            return f"CONTEXT_SET: {verdict.query_subject}"
        return f"HOLD: abstained ({verdict.detail or 'uncertain'})"


_EAR_SYSTEM_PROMPT = (
    "You are a strictly stateless semantic parser. Output ONLY one compact JSON object on a single line, "
    "with no explanation or markdown. NEVER answer the question yourself and NEVER invent words not in the input; "
    "extract ONLY the named subject/entity tokens verbatim from the input sentence.\n"
    "Map the input sentence into one of four intents:\n"
    '1. Teaching a fact or link (declarative statement): {"intent":"TEACH","subject":"<A>","object":"<B>"}\n'
    '2. Asking a question about one named entity (starts with What/Which/Where/Who or ends with ?): {"intent":"ASK","subject":"<A>"}\n'
    '3. Asking for a route or path between two named entities: {"intent":"PLAN","start":"<A>","goal":"<B>"}\n'
    '4. Setting the current operating context or situation: {"intent":"CONTEXT","situation":"<C>"}\n'
    "Examples:\n"
    'Input: Remember that beacon K1 leads to station K2.\n'
    'Output: {"intent":"TEACH","subject":"K1","object":"K2"}\n'
    'Input: Which station is linked to beacon K1?\n'
    'Output: {"intent":"ASK","subject":"K1"}\n'
    'Input: What code does unit M4 hold?\n'
    'Output: {"intent":"ASK","subject":"M4"}\n'
    'Input: How do we travel from K1 to K9?\n'
    'Output: {"intent":"PLAN","start":"K1","goal":"K9"}\n'
    'Input: We are now operating under situation ModeZ.\n'
    'Output: {"intent":"CONTEXT","situation":"ModeZ"}'
)

# Per-act Mouth prompts: the pure-physics core ALREADY chose the speech act deterministically.
# The stateless LLM Mouth NEVER routes acts or sees raw `held: false` enum fields.
_MOUTH_ACT_PROMPTS: dict[str, str] = {
    "ASSERT": (
        "You are the stateless voice of a pure-physics Living Mind core. "
        "State the EXACT answer provided by the core in one clear, natural English sentence. "
        "You MUST obey the core's exact answer word-for-word even if it contradicts outside world knowledge. "
        "NEVER mention outside real-world facts, NEVER doubt the core, and NEVER output JSON or labels."
    ),
    "PATH": (
        "You are the stateless voice of a pure-physics Living Mind core. "
        "Describe the EXACT step-by-step route provided by the core in one clear, natural English sentence, "
        "listing every waypoint in exact order. NEVER output JSON or internal labels."
    ),
    "HOLD": (
        "You are the stateless voice of a pure-physics Living Mind core. "
        "The core ABSTAINED because it has not learned the answer yet. "
        "Write one polite, concise English sentence stating ONLY that the Living Mind does not know this yet "
        "and abstains. STRICT RULE: NEVER guess and NEVER supply any answer from your own outside knowledge."
    ),
    "LEARNED": (
        "You are the stateless voice of a pure-physics Living Mind core. "
        "Write one concise, natural English sentence confirming that the Living Mind stored the given lesson. "
        "NEVER output JSON or internal labels."
    ),
    "CONTEXT_SET": (
        "You are the stateless voice of a pure-physics Living Mind core. "
        "Write one concise, natural English sentence confirming that the Living Mind switched to the given operating context. "
        "NEVER output JSON or internal labels."
    ),
}

_PROSE_EAR_SYSTEM_PROMPT = (
    "You are a strictly stateless semantic parser for messy open-form human prose and conversation.\n"
    "Output ONE JSON object per line (no markdown, no explanations, no prose). If there are zero facts and zero "
    "questions (pure small talk only), output ONLY the single word: NONE\n"
    "Ignore filler, jokes, apologies, and greetings. NEVER answer questions yourself and NEVER invent entities "
    "not present in the message.\n"
    "Allowed JSON object formats (exact double quotes and curly braces):\n"
    '{"intent": "TEACH", "subject": "EntityA", "object": "EntityB"}\n'
    '{"intent": "ASK", "subject": "EntityA"}\n'
    '{"intent": "PLAN", "start": "EntityA", "goal": "EntityB"}\n'
    '{"intent": "CONTEXT", "situation": "ModeName"}\n'
    "Examples:\n"
    'Input: Hey sorry I am late! Quick update: Mira moved to East Wing, and East Wing connects straight to Lab Nine.\n'
    'Output:\n'
    '{"intent": "TEACH", "subject": "Mira", "object": "East Wing"}\n'
    '{"intent": "TEACH", "subject": "East Wing", "object": "Lab Nine"}\n'
    'Input: Haha awesome, thanks so much! Hope your afternoon is going great.\n'
    'Output:\n'
    'NONE\n'
    'Input: Wait a sec, where did Mira end up again? Was she in Basement or somewhere else?\n'
    'Output:\n'
    '{"intent": "ASK", "subject": "Mira"}\n'
    'Input: Oh wait, Lab Nine now links to Roof Deck. By the way, how do we get from East Wing to Roof Deck?\n'
    'Output:\n'
    '{"intent": "TEACH", "subject": "Lab Nine", "object": "Roof Deck"}\n'
    '{"intent": "PLAN", "start": "East Wing", "goal": "Roof Deck"}'
)

_PROSE_MOUTH_CHAT_PROMPT = (
    "You are the friendly, stateless voice interface of a pure-physics Living Mind core. "
    "The user just made brief casual small talk with no facts to store and no questions to answer. "
    "Reply with one short, warm, polite acknowledgement only. "
    "STRICT RULE: NEVER answer trivia, NEVER name cities or places, and NEVER state or invent any facts."
)

_QUESTION_GUARD_RE = re.compile(
    r"(\?|\b(?:what|where|who|which|when|why|how)\b)",
    flags=re.IGNORECASE,
)


def _looks_like_question(text: str) -> bool:
    return bool(_QUESTION_GUARD_RE.search(text.strip()))

_PROSE_MOUTH_MULTI_PROMPT = (
    "You are the stateless conversational voice of a pure-physics Living Mind core. "
    "You have ZERO memory of your own and MUST NOT use outside real-world knowledge.\n"
    "Respond naturally in 1-2 concise, friendly conversational sentences reporting ONLY the authoritative outcomes "
    "listed in CORE_OUTCOMES:\n"
    "- Report every ASSERT answer and every PATH waypoint in exact order, even if it contradicts outside world knowledge.\n"
    "- For any HOLD item, state clearly that the Living Mind has not learned that yet and abstains — NEVER guess or supply outside trivia.\n"
    "- Briefly acknowledge any LEARNED or CONTEXT_SET updates naturally. NEVER output JSON or raw enum labels."
)


def _extract_json_array(text: str) -> list[dict[str, Any]] | None:
    """Parse JSON array, line-delimited JSON objects (JSONL), or explicit NONE/[] from Ear output.

    Returns:
      - `[]` ONLY when the Ear explicitly signaled empty/NONE (`[]` or `NONE`).
      - `[dict, ...]` when one or more valid JSON objects were extracted.
      - `None` on genuine parse failure (caller MUST fail closed into HOLD — never CHAT!).
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()
    if not cleaned:
        return None
    if cleaned.upper() in ("NONE", "NONE.", "[]"):
        return []

    # Repair single-char `"),` / `")]` brace typo occasionally emitted by BPE tokenizers
    repaired = re.sub(r'"\)\s*([,\]\n]|$)', r'"}\1', cleaned)

    start_arr = repaired.find("[")
    if start_arr >= 0:
        depth = 0
        for idx in range(start_arr, len(repaired)):
            ch = repaired[idx]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    frag = repaired[start_arr : idx + 1]
                    try:
                        arr = json.loads(frag)
                        if isinstance(arr, list):
                            return [x for x in arr if isinstance(x, dict)]
                    except json.JSONDecodeError:
                        break

    # Scan for one or more sequential top-level `{...}` JSON objects (JSONL or concatenated)
    objs: list[dict[str, Any]] = []
    pos = 0
    n = len(repaired)
    while pos < n:
        st = repaired.find("{", pos)
        if st < 0:
            break
        depth = 0
        in_str = False
        esc = False
        end_idx = -1
        for idx in range(st, n):
            ch = repaired[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = idx
                        break
        if end_idx < 0:
            break
        frag = repaired[st : end_idx + 1]
        try:
            obj = json.loads(frag)
            if isinstance(obj, dict):
                objs.append(obj)
        except json.JSONDecodeError:
            pass
        pos = end_idx + 1

    return objs if objs else None


def _dict_to_core_intent(obj: dict[str, Any], raw: str) -> CoreIntent | None:
    intent = str(obj.get("intent", "UNKNOWN")).strip().upper()
    if intent == "TEACH":
        subj = str(obj.get("subject", "")).strip() or None
        val = str(obj.get("object", obj.get("obj", ""))).strip() or None
        if subj and val:
            return CoreIntent("TEACH", subject=subj, obj=val, raw_output=raw)
    elif intent == "ASK":
        subj = str(obj.get("subject", "")).strip() or None
        if subj:
            return CoreIntent("ASK", subject=subj, raw_output=raw)
    elif intent == "PLAN":
        st = str(obj.get("start", obj.get("subject", ""))).strip() or None
        gl = str(obj.get("goal", obj.get("object", ""))).strip() or None
        if st and gl:
            return CoreIntent("PLAN", start=st, goal=gl, raw_output=raw)
    elif intent == "CONTEXT":
        sit = str(obj.get("situation", obj.get("context", obj.get("subject", "")))).strip() or None
        if sit:
            return CoreIntent("CONTEXT", situation=sit, raw_output=raw)
    return None


_NOCORE_SYSTEM_PROMPT = (
    "Answer the user's question concisely in one sentence. "
    "If you do not know the answer, say you do not know."
)


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                frag = cleaned[start : idx + 1]
                try:
                    obj = json.loads(frag)
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


class FrozenHFLanguageShell:
    """Strictly stateless (`dK/dt = 0`), removable HuggingFace CausalLM Ear/Mouth shell.

    Every single `parse_utterance` and `verbalize_verdict` call constructs a brand-new,
    zero-history single-turn prompt, runs greedy deterministic decoding (`do_sample=False`),
    and discards all KV caches immediately upon return. Zero weights are updated, zero
    conversation history is stored, and zero core decisions are made inside the shell.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_name: str,
        max_ear_tokens: int = 64,
        max_mouth_tokens: int = 72,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._model_name = str(model_name)
        self._max_ear_tokens = int(max_ear_tokens)
        self._max_mouth_tokens = int(max_mouth_tokens)
        self._model.eval()

    @property
    def shell_name(self) -> str:
        return self._model_name

    def _run_stateless_chat(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = f"{system_prompt}\n\nUser: {user_prompt}\nAssistant:"

        dev = next(self._model.parameters()).device
        enc = self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(dev)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(dev)
        prompt_len = int(input_ids.shape[1])

        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._tokenizer.eos_token_id

        with torch.no_grad():
            out_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
        gen_ids = out_ids[0, prompt_len:].detach().cpu().tolist()
        # Explicitly drop all transient tensors; ZERO KV carry-over across turns.
        del input_ids, attn_mask, out_ids
        return str(self._tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()

    def parse_utterance(self, user_text: str) -> CoreIntent:
        raw = self._run_stateless_chat(
            _EAR_SYSTEM_PROMPT,
            f"Input: {user_text.strip()}\nOutput:",
            self._max_ear_tokens,
        )
        obj = _extract_first_json_object(raw)
        if obj is None:
            return CoreIntent("UNKNOWN", raw_output=raw)
        intent = str(obj.get("intent", "UNKNOWN")).strip().upper()
        if intent == "TEACH":
            subj = str(obj.get("subject", "")).strip() or None
            val = str(obj.get("object", obj.get("obj", ""))).strip() or None
            if subj and val:
                return CoreIntent("TEACH", subject=subj, obj=val, raw_output=raw)
        elif intent == "ASK":
            subj = str(obj.get("subject", "")).strip() or None
            if subj:
                return CoreIntent("ASK", subject=subj, raw_output=raw)
        elif intent == "PLAN":
            st = str(obj.get("start", obj.get("subject", ""))).strip() or None
            gl = str(obj.get("goal", obj.get("object", ""))).strip() or None
            if st and gl:
                return CoreIntent("PLAN", start=st, goal=gl, raw_output=raw)
        elif intent == "CONTEXT":
            sit = str(obj.get("situation", obj.get("context", obj.get("subject", "")))).strip() or None
            if sit:
                return CoreIntent("CONTEXT", situation=sit, raw_output=raw)
        return CoreIntent("UNKNOWN", raw_output=raw)

    def verbalize_verdict(self, user_text: str, verdict: CoreVerdict) -> str:
        act = verdict.act if verdict.act in _MOUTH_ACT_PROMPTS else "HOLD"
        sys_prompt = _MOUTH_ACT_PROMPTS[act]
        if act == "ASSERT":
            prompt = (
                f"User question: {user_text.strip()}\n"
                f"Authoritative Living Mind answer for {verdict.query_subject}: {verdict.answer}\n"
                "Reply in one natural sentence stating this exact answer:"
            )
        elif act == "PATH":
            route_str = " -> ".join(verdict.path)
            prompt = (
                f"User question: {user_text.strip()}\n"
                f"Authoritative Living Mind route: {route_str}\n"
                "Reply in one natural sentence stating this exact step-by-step route:"
            )
        elif act == "HOLD":
            # Deliberately avoid repeating trigger facts that invite pretrained completion;
            # tell the Mouth only the topic so it phrases a clean, natural abstention.
            topic = verdict.query_subject or "that question"
            prompt = (
                f"Topic asked about: {topic}\n"
                "The Living Mind has not learned this yet and abstains.\n"
                "Reply in one polite sentence saying the Living Mind does not know yet and abstains:"
            )
        elif act == "LEARNED":
            prompt = (
                f"Lesson stored by Living Mind: {verdict.query_subject} -> {verdict.answer}\n"
                "Confirm briefly in one natural sentence:"
            )
        else:
            prompt = (
                f"Active situation updated by Living Mind to: {verdict.query_subject}\n"
                "Confirm briefly in one natural sentence:"
            )
        return self._run_stateless_chat(sys_prompt, prompt, self._max_mouth_tokens)

    def answer_without_core(self, user_text: str) -> str:
        """Causal control: run the exact same stateless shell with NO Living Mind core attached."""
        return self._run_stateless_chat(_NOCORE_SYSTEM_PROMPT, user_text.strip(), self._max_mouth_tokens)

    def parse_prose_turn(self, user_text: str, *, max_new_tokens: int = 200) -> list[CoreIntent]:
        """Stateless Ear for messy multi-sentence prose & conversation (returns 0..N atomic intents).

        Fail-closed guarantee:
          - Valid explicit `NONE`/`[]` returns `[]` (pure small talk ONLY when text is not a question).
          - Malformed/unparseable Ear output returns `[CoreIntent("UNKNOWN", ...)]` so `step_prose`
            fails closed into `HOLD` instead of ever falling through into unconstrained `CHAT`!
        """
        raw = self._run_stateless_chat(
            _PROSE_EAR_SYSTEM_PROMPT,
            f"Input: {user_text.strip()}\nOutput:",
            max_new_tokens,
        )
        items = _extract_json_array(raw)
        if items is None:
            return [CoreIntent("UNKNOWN", raw_output=raw)]
        out: list[CoreIntent] = []
        for obj in items:
            ci = _dict_to_core_intent(obj, raw)
            if ci is not None:
                out.append(ci)
        if items and not out:
            return [CoreIntent("UNKNOWN", raw_output=raw)]
        return out

    def verbalize_turn_verdicts(
        self, user_text: str, verdicts: list[CoreVerdict], *, max_new_tokens: int = 110
    ) -> str:
        """Stateless conversational Mouth rendering 0..N authoritative core verdicts naturally."""
        if not verdicts:
            return self._run_stateless_chat(
                _PROSE_MOUTH_CHAT_PROMPT,
                f"User message: {user_text.strip()}\nReply warmly in one concise sentence:",
                max_new_tokens,
            )
        if len(verdicts) == 1:
            return self.verbalize_verdict(user_text, verdicts[0])

        # Build clean, trivia-safe summary of outcomes: NEVER repeat raw user trivia triggers when HOLD!
        has_hold = any(v.act == "HOLD" for v in verdicts)
        lines: list[str] = []
        for v in verdicts:
            if v.act == "LEARNED":
                lines.append(f"- Stored lesson: {v.query_subject} -> {v.answer}")
            elif v.act == "CONTEXT_SET":
                lines.append(f"- Switched active context to: {v.query_subject}")
            elif v.act == "ASSERT":
                lines.append(f"- Authoritative answer for {v.query_subject}: {v.answer}")
            elif v.act == "PATH":
                lines.append(f"- Authoritative step-by-step route: {' -> '.join(v.path)}")
            else:
                topic = v.query_subject or "that question"
                lines.append(f"- ABSTAINED (not learned yet) on topic: {topic}")

        outcomes_txt = "\n".join(lines)
        if has_hold:
            # Withhold raw user_text when any item is HOLD to prevent pretrained trivia completion!
            prompt = f"CORE_OUTCOMES:\n{outcomes_txt}\nReply naturally covering only these outcomes:"
        else:
            prompt = (
                f"User message: {user_text.strip()}\n"
                f"CORE_OUTCOMES:\n{outcomes_txt}\n"
                "Reply naturally in 1-2 sentences covering all outcomes:"
            )
        return self._run_stateless_chat(_PROSE_MOUTH_MULTI_PROMPT, prompt, max_new_tokens)


# ==============================================================================
# HOT-SWAPPABLE DETACHABLE SESSION COORDINATOR
# ==============================================================================


class DetachableLivingMindSession:
    """Pairs an authoritative pure-physics core with a hot-swappable stateless language shell.

    Enforces:
      - `attach_shell` / `detach_shell` / `swap_shell` NEVER mutate the pure-physics core
        (`0`-bit `state_digest()` invariance verified on every swap!).
      - Read-only turns (`ASK` / `PLAN`) NEVER mutate the pure-physics core.
      - Separated `(Ear, Core, Mouth)` execution and telemetry on every turn.
    """

    def __init__(
        self,
        core: PurePhysicsCore,
        shell: StatelessShellBackend | None = None,
    ) -> None:
        self.core = core
        self._shell: StatelessShellBackend = shell if shell is not None else UnpluggedSymbolicShell()
        self.history: list[ShellTurnRecord] = []
        self.swap_log: list[dict[str, Any]] = []

    @property
    def shell(self) -> StatelessShellBackend:
        return self._shell

    def detach_shell(self) -> dict[str, Any]:
        """Unplug the active language shell completely, reverting to raw symbolic core readout."""
        return self.swap_shell(UnpluggedSymbolicShell())

    def swap_shell(self, new_shell: StatelessShellBackend) -> dict[str, Any]:
        """Hot-swap the stateless language shell with verified 0-bit core state invariance."""
        dig_before = self.core.state_digest()
        old_name = self._shell.shell_name
        self._shell = new_shell
        dig_after = self.core.state_digest()
        if dig_before != dig_after:
            raise RuntimeError(f"Core state mutated during shell swap: {dig_before} != {dig_after}")
        evt = {
            "from_shell": old_name,
            "to_shell": new_shell.shell_name,
            "state_digest": dig_after,
            "zero_bit_invariant": True,
        }
        self.swap_log.append(evt)
        return evt

    def step(
        self,
        user_text: str,
        *,
        read_cut_mask: int = 0,
        teach_repeats: int = 3,
        allow_writes: bool = True,
    ) -> ShellTurnRecord:
        """Execute one complete stateless Ear -> Pure-Physics Core -> Stateless Mouth cycle.

        When `allow_writes=False`, any write intent (`TEACH` / `CONTEXT`) emitted by a
        misbehaving Ear is blocked before reaching the pure-physics core (preserving exact
        0-bit `state_digest()` invariance and emitting an epistemic `HOLD`).
        """
        import time

        dig_before = self.core.state_digest()

        t0 = time.perf_counter()
        intent = self._shell.parse_utterance(user_text)
        ear_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if (not allow_writes) and intent.intent in ("TEACH", "CONTEXT"):
            verdict = CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.core.backend_name,
                state_digest=dig_before,
                query_subject=intent.subject or intent.situation,
                cut_mask=int(read_cut_mask),
                detail=f"write_blocked_by_host:{intent.intent}",
            )
        else:
            verdict = self.execute_intent(intent, read_cut_mask=read_cut_mask, teach_repeats=teach_repeats)
        core_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        response = self._shell.verbalize_verdict(user_text, verdict)
        mouth_ms = (time.perf_counter() - t2) * 1000.0

        dig_after = self.core.state_digest()
        if ((not allow_writes) or intent.intent in ("ASK", "PLAN", "UNKNOWN")) and dig_before != dig_after:
            raise RuntimeError(f"Read-only turn ({intent.intent}) mutated core digest!")

        rec = ShellTurnRecord(
            turn_index=len(self.history),
            shell_name=self._shell.shell_name,
            user_text=user_text,
            intent=intent,
            verdict=verdict,
            response_text=response,
            digest_before=dig_before,
            digest_after=dig_after,
            ear_ms=ear_ms,
            core_ms=core_ms,
            mouth_ms=mouth_ms,
        )
        self.history.append(rec)
        return rec

    def step_prose(
        self,
        user_text: str,
        *,
        read_cut_mask: int = 0,
        teach_repeats: int = 3,
        allow_writes: bool = True,
    ) -> ProseTurnRecord:
        """Execute one messy open-form conversational turn (0..N extracted atomic events).

        Enforces:
          - Pure small talk (`[]` intents) performs ZERO writes and preserves 0-bit `state_digest()`.
          - Read-only turns (`allow_writes=False` or no `TEACH`/`CONTEXT` intents) preserve 0-bit digest.
          - Mixed turns (e.g., teach + ask/plan in one rambling paragraph) execute sequentially on the
            pure-physics core and render all authoritative core verdicts in one natural reply.
        """
        import time

        dig_before = self.core.state_digest()

        t0 = time.perf_counter()
        if hasattr(self._shell, "parse_prose_turn"):
            intents = list(self._shell.parse_prose_turn(user_text))  # type: ignore[attr-defined]
        else:
            parts = [p.strip() for p in re.split(r"[;\n]+", user_text) if p.strip()]
            intents = []
            for p in parts:
                ci = self._shell.parse_utterance(p)
                if ci.intent != "UNKNOWN":
                    intents.append(ci)
        ear_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        verdicts: list[CoreVerdict] = []
        any_write_executed = False
        # FAIL-CLOSED QUESTION GUARD: if the user asked a question (`?`/wh-word) and the Ear
        # emitted 0 intents, NEVER route to unconstrained CHAT — force epistemic HOLD!
        if (not intents) and _looks_like_question(user_text):
            verdicts.append(
                CoreVerdict(
                    act="HOLD",
                    held=True,
                    core_backend=self.core.backend_name,
                    state_digest=dig_before,
                    query_subject="that question",
                    cut_mask=int(read_cut_mask),
                    detail="unparsed_question_fail_closed",
                )
            )
        for intent in intents:
            if (not allow_writes) and intent.intent in ("TEACH", "CONTEXT"):
                verdicts.append(
                    CoreVerdict(
                        act="HOLD",
                        held=True,
                        core_backend=self.core.backend_name,
                        state_digest=self.core.state_digest(),
                        query_subject=intent.subject or intent.situation,
                        cut_mask=int(read_cut_mask),
                        detail=f"write_blocked_by_host:{intent.intent}",
                    )
                )
            else:
                if intent.intent in ("TEACH", "CONTEXT"):
                    any_write_executed = True
                verdicts.append(
                    self.execute_intent(intent, read_cut_mask=read_cut_mask, teach_repeats=teach_repeats)
                )
        core_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if hasattr(self._shell, "verbalize_turn_verdicts"):
            response = str(self._shell.verbalize_turn_verdicts(user_text, verdicts))  # type: ignore[attr-defined]
        elif not verdicts:
            response = "CHAT_NOOP (0 core writes)"
        else:
            response = " | ".join(self._shell.verbalize_verdict(user_text, v) for v in verdicts)
        mouth_ms = (time.perf_counter() - t2) * 1000.0

        dig_after = self.core.state_digest()
        if (not any_write_executed) and dig_before != dig_after:
            raise RuntimeError("Non-writing prose turn mutated core state digest!")

        return ProseTurnRecord(
            turn_index=len(self.history),
            shell_name=self._shell.shell_name,
            user_text=user_text,
            intents=tuple(intents),
            verdicts=tuple(verdicts),
            response_text=response,
            digest_before=dig_before,
            digest_after=dig_after,
            ear_ms=ear_ms,
            core_ms=core_ms,
            mouth_ms=mouth_ms,
        )

    def execute_intent(
        self,
        intent: CoreIntent,
        *,
        read_cut_mask: int = 0,
        teach_repeats: int = 3,
    ) -> CoreVerdict:
        """Dispatch a structured intent directly into the pure-physics core (independent of shell)."""
        if intent.intent == "TEACH" and intent.subject and intent.obj:
            return self.core.teach_fact(intent.subject, intent.obj, repeats=teach_repeats)
        if intent.intent == "CONTEXT" and intent.situation:
            return self.core.set_context(intent.situation)
        if intent.intent == "ASK" and intent.subject:
            return self.core.ask_fact(intent.subject, read_cut_mask=read_cut_mask)
        if intent.intent == "PLAN" and intent.start and intent.goal:
            return self.core.plan_path(intent.start, intent.goal, read_cut_mask=read_cut_mask)
        return CoreVerdict(
            act="HOLD",
            held=True,
            core_backend=self.core.backend_name,
            state_digest=self.core.state_digest(),
            cut_mask=int(read_cut_mask),
            detail=f"unparsed_intent:{intent.intent}",
        )
