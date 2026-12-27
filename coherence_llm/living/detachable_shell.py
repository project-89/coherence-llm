"""Strictly Stateless, Detachable Language Shell (Weld #2) for Pure-Physics Living Mind Cores.

Enforces the hard architectural wall between pure-physics coupled-oscillator cognition
(`dK/dt != 0`, zero neural networks in the substrate) and a removable, hot-swappable
natural-language I/O shell (`dK/dt = 0`, zero persistent state, zero memory writes,
zero agency decisions):

  1. **Stateless Ear (`parse_utterance`):** Maps ONE isolated natural-language utterance
     into a structured `CoreIntent` (`TEACH | ASK | PLAN | CONTEXT`) with ZERO conversation
     history and ZERO access to core memory.
  2. **Authoritative Pure-Physics Core (`PurePhysicsU12Bridge` / `PurePhysicsCoreBridge`):**
     Owns 100% of persistent living couplings (`dK/dt != 0`), Stage-2 3-tier archive
     (`create_u11(m > 0)`), situation disambiguation, multi-hop wave planning
     (`cc_u7_look_ahead` / `cc_u7_wavefront`), epistemic `HOLD` abstention (`leastLead` /
     `cc_u7_deliberate_mirror`), orthogonal frame reflection (`save_reflected` /
     `wake_reflected`, including full `det(Q) = -1` Householder reflection), and cryptographic
     state digest (`state_digest`). ZERO duplicate Python `clr_step` plasticity loops live here.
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
from typing import Any, Protocol, Sequence

SINGLE_OWNER_PLASTICITY_CORE: bool = True
HAS_PYTHON_CLR_LOOP: bool = False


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
    """Exact orthogonal matrix Q in O(dim) (signed cyclic shift, exact round-trip in U9..U12)."""
    mat = [0.0] * (dim * dim)
    for i in range(dim):
        j = (i + shift) % dim
        sign = -1.0 if (i % 2 == 1) else 1.0
        mat[i * dim + j] = sign
    return mat


def _householder_reflection_matrix(dim: int) -> list[float]:
    """Exact dense orthogonal reflection `Q = I - 2 v v^T` with `det(Q) = -1` (`reflect_mode=2`)."""
    v = [float(i + 1) for i in range(dim)]
    norm_sq = sum(x * x for x in v)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    u = [x * inv_norm for x in v]
    mat = [0.0] * (dim * dim)
    for i in range(dim):
        for j in range(dim):
            base = 1.0 if i == j else 0.0
            mat[i * dim + j] = base - 2.0 * u[i] * u[j]
    return mat


def _resolve_core_root_and_lib(
    *,
    core_root: str | Path | None = None,
    lib_path: str | Path | None = None,
    enable_u10: bool = False,
) -> tuple[Path, Path]:
    """Portable resolution of `coherence_u7.py` directory and compiled `libcoherence_ffi` binary.

    Resolves strictly from explicit arguments, environment variables (`COHERENCE_CORE_LIB`,
    `COHERENCE_CORE_ROOT`, `COHERENCE_CORE_U12_ROOT`, `COHERENCE_CORE_U10_ROOT`,
    `COHERENCE_CORE_U9_ROOT`), or sibling `../coherence-core` — ZERO hardcoded workstation paths.
    """
    lib_env = os.environ.get("COHERENCE_CORE_LIB")
    resolved_lib = Path(lib_path) if lib_path is not None else (Path(lib_env) if lib_env else None)

    root_candidates: list[Path] = []
    if core_root is not None:
        root_candidates.append(Path(core_root))
    for env_key in (
        "COHERENCE_CORE_ROOT",
        "COHERENCE_CORE_U12_ROOT",
        *(("COHERENCE_CORE_U10_ROOT",) if enable_u10 else ()),
    ):
        val = os.environ.get(env_key)
        if val:
            root_candidates.append(Path(val))
    # `Carbon P2-01`: when COHERENCE_CORE_LIB is set (especially with enable_u10=True),
    # infer <core_root> from resolved_lib's parent BEFORE falling back to legacy U9 root!
    if resolved_lib is not None:
        parent = resolved_lib.resolve().parent
        if parent.name == "release" and parent.parent.name == "target":
            root_candidates.append(parent.parent.parent)
    u9_val = os.environ.get("COHERENCE_CORE_U9_ROOT")
    if u9_val:
        root_candidates.append(Path(u9_val))
    sibling = Path(__file__).resolve().parents[3] / "coherence-core"
    root_candidates.append(sibling)

    chosen_root: Path | None = None
    for cand in root_candidates:
        if (cand / "python" / "coherence_u7.py").is_file():
            chosen_root = cand
            break

    if chosen_root is None:
        raise FileNotFoundError(
            "Compiled coherence-core Python binding (`python/coherence_u7.py`) not found. "
            "Pass core_root=... or set COHERENCE_CORE_ROOT / COHERENCE_CORE_LIB."
        )

    if resolved_lib is None:
        for fname in ("libcoherence_ffi.dylib", "libcoherence_ffi.so"):
            cand_lib = chosen_root / "target" / "release" / fname
            if cand_lib.is_file():
                resolved_lib = cand_lib
                break
    if resolved_lib is None or not resolved_lib.is_file():
        raise FileNotFoundError(
            f"Compiled libcoherence_ffi shared library not found under {chosen_root} or COHERENCE_CORE_LIB."
        )
    return chosen_root, resolved_lib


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
    """Bridge to certified compiled pure-physics `coherence-core` `U12` (`create_u11(m > 0)`) / `U10` / `U9`.

    Compiled Rust FFI (`libcoherence_ffi`) is the SOLE plasticity & 3-tier cooling owner:
    all bond learning (`dK/dt != 0`), Stage-2 archive consolidation/patching, situation
    disambiguation, multi-hop wave planning (`cc_u7_look_ahead` / `cc_u7_wavefront`),
    epistemic HOLD gating (`leastLead` / `cc_u7_deliberate_mirror`), orthogonal frame
    reflection (`save_reflected` / `wake_reflected`, including full `det(Q) = -1` Householder),
    and cryptographic `state_digest()` execute exclusively inside compiled Rust FFI.
    """

    def __init__(
        self,
        *,
        core_root: str | Path | None = None,
        lib_path: str | Path | None = None,
        dim: int = 64,
        v_cap: int = 64,
        e_cap: int = 512,
        sink_cap: int = 0,
        cold_cap: int = 256,
        archive_m: int = 0,
        reserved_revision_slots: int = 0,
        lifetime: int = 9101,
        eta: float = 0.5,
        coordination: float = 10.0,
        beta: float = 8.0,
        hold_margin: float = 0.01,
        alpha_ctx: float = 0.25,
        roles: int = 0,
        slow_bank: bool = False,
        eta_slow: float = 0.1,
        initial_edge_k_grid: int = 250_000_000,
        enable_u10: bool = False,
        enable_u11: bool = False,
        u10_write_cuts: int = 0,
        ext_cut_mask: int = 0,
        expected_build_id: str | None = None,
    ) -> None:
        root, resolved_lib = _resolve_core_root_and_lib(
            core_root=core_root, lib_path=lib_path, enable_u10=(enable_u10 or enable_u11 or archive_m > 0)
        )
        py_dir = root / "python"
        u7 = _load_u7_binding(py_dir)

        self._u7 = u7
        self._lib_path = resolved_lib
        self._lib = u7.load_library(resolved_lib)
        self._build_id = u7.build_id(self._lib)
        if expected_build_id is not None and self._build_id != expected_build_id:
            raise RuntimeError(f"Core build_id mismatch: {self._build_id} != {expected_build_id}")
        self._archive_m = int(archive_m)
        self._reserved_revision_slots = int(reserved_revision_slots)
        self._u11_enabled = bool(enable_u11 or self._archive_m > 0)
        self._u10_enabled = bool(enable_u10 or self._u11_enabled)
        self._u10_write_cuts = int(u10_write_cuts)
        self._ext_cut_mask = int(ext_cut_mask)
        self._dim = int(dim)
        self._v_cap = int(v_cap)
        self._lifetime = int(lifetime)
        self._initial_edge_k_grid = int(initial_edge_k_grid)
        self._tmpdir = tempfile.TemporaryDirectory(
            prefix="u12-shell-" if self._u11_enabled else ("u10-shell-" if self._u10_enabled else "u9-shell-")
        )
        self._custody_path = Path(self._tmpdir.name) / "core_custody"

        eff_sink = int(sink_cap) if int(sink_cap) > 0 else (4 if self._archive_m > 0 else 0)
        eff_cold = int(cold_cap)
        if self._archive_m > 0 and eff_cold < eff_sink + self._archive_m + self._reserved_revision_slots:
            eff_cold = eff_sink + self._archive_m + self._reserved_revision_slots + 8

        cfg = u7.ConfigC()
        cfg.lifetime = self._lifetime
        cfg.dim = self._dim
        cfg.v_cap = self._v_cap
        cfg.e_cap = int(e_cap)
        cfg.sink_cap = eff_sink
        cfg.cold_cap = eff_cold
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
        cfg.eta_slow = float(eta_slow)
        cfg.bell_h = 1.0
        cfg.route_write = 0
        cfg.route_read = 0
        cfg.hold_states = 0
        cfg.slow_bank = 1 if slow_bank else 0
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
        if self._u11_enabled:
            if not hasattr(u7.OrganismU7, "create_u11"):
                self.close()
                raise RuntimeError(f"Loaded core at {root} does not support U11/U12 create_u11.")
            self._org = u7.OrganismU7.create_u11(
                cfg,
                self._custody_path,
                write_cuts=self._u10_write_cuts,
                ext_cut_mask=self._ext_cut_mask,
                m=self._archive_m,
                expected_build_id=self._build_id,
                lib_path=self._lib_path,
            )
        else:
            self._org = u7.OrganismU7.create(
                cfg, self._custody_path, expected_build_id=self._build_id, lib_path=self._lib_path
            )
            if self._u10_enabled:
                if not hasattr(self._org, "enable_u10"):
                    self.close()
                    raise RuntimeError(f"Loaded core at {root} does not support U10 (enable_u10 missing).")
                self._org.enable_u10(self._u10_write_cuts)

        # Pure lexicon bijection (label <-> site index & symbol ID); NO facts or CLR plasticity stored here!
        self._label_to_site: dict[str, int] = {}
        self._site_to_display: dict[int, str] = {}
        self._symbol_to_display: dict[int, str] = {}
        self._site_vectors: dict[int, tuple[float, ...]] = {}
        self._opened_edges: set[tuple[int, int]] = set()
        self._leaf_id: int = 0
        self._symbol_base: int = 1000

    @property
    def backend_name(self) -> str:
        if self._u11_enabled:
            tag = "coherence-core-u12"
        elif self._u10_enabled:
            tag = "coherence-core-u10"
        else:
            tag = "coherence-core-u9"
        return f"{tag}:{self._build_id[:12]}"

    @property
    def u11_enabled(self) -> bool:
        return self._u11_enabled

    @property
    def archive_m(self) -> int:
        return self._archive_m

    @property
    def site_vectors(self) -> dict[int, tuple[float, ...]]:
        return dict(self._site_vectors)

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
        if site_idx in self._site_vectors:
            return list(self._site_vectors[site_idx])
        if 0 <= site_idx < self._dim:
            v = [0.0] * self._dim
            v[site_idx] = 1.0
            return v
        raise KeyError(
            f"No admitted site vector stored for site_idx={site_idx} (dim={self._dim}); "
            "admit with explicit vector first."
        )

    def _site_vector(self, site_idx: int) -> list[float]:
        """Return the real stored admitted vector for `site_idx` (supports `site_idx >= dim`, `P1-04`)."""
        if site_idx in self._site_vectors:
            return list(self._site_vectors[site_idx])
        return self._basis(site_idx)

    def state_digest(self) -> str:
        return str(self._org.state_digest())

    def admit_symbol(self, label: str, *, vector: Sequence[float] | None = None) -> int:
        """Admit a symbol into compiled core's site manifold using its real vector (or orthogonal basis)."""
        key = _norm_label(label)
        if key in self._label_to_site:
            return self._label_to_site[key]
        if len(self._label_to_site) >= self._v_cap:
            raise RuntimeError(f"Core site capacity exhausted ({self._v_cap})")
        next_idx = len(self._label_to_site)
        sym_id = self._symbol_base + next_idx
        if vector is not None:
            vec = [float(x) for x in vector]
            if len(vec) != self._dim:
                raise ValueError(f"Expected vector dim {self._dim}, got {len(vec)}")
        else:
            if next_idx >= self._dim:
                raise RuntimeError(f"Orthogonal basis exhausted ({self._dim}); supply explicit vector.")
            vec = [0.0] * self._dim
            vec[next_idx] = 1.0
        site_idx = self._org.admit_site(sym_id, vec)
        self._label_to_site[key] = site_idx
        self._site_to_display[site_idx] = label.strip()
        self._symbol_to_display[sym_id] = label.strip()
        self._site_vectors[site_idx] = tuple(vec)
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

    def teach_fact(
        self,
        subject: str,
        obj: str,
        *,
        repeats: int = 3,
        subject_vector: Sequence[float] | None = None,
        obj_vector: Sequence[float] | None = None,
    ) -> CoreVerdict:
        """Teach a lived directional observation `(subject -> obj)` using real admitted site vectors (`P1-04`)."""
        i = self.admit_symbol(subject, vector=subject_vector)
        j = self.admit_symbol(obj, vector=obj_vector)
        self._ensure_edge(i, j)
        vec_i = self._site_vector(i)
        vec_j = self._site_vector(j)
        last_margin = 0.0
        for _ in range(max(1, int(repeats))):
            step_out, _ = self._org.step_observe(
                lifetime=self._lifetime,
                leaf_id=self._leaf_id,
                key=vec_i,
                val=vec_j,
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

    def set_context(self, situation: str, *, vector: Sequence[float] | None = None) -> CoreVerdict:
        """Observe a situation marker in compiled core's episodic stream using its real admitted vector."""
        s = self.admit_symbol(situation, vector=vector)
        vec_s = self._site_vector(s)
        step_out, _ = self._org.step_observe(
            lifetime=self._lifetime,
            leaf_id=self._leaf_id,
            key=vec_s,
            val=vec_s,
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
        """Read-only 0-bit digest-invariant recall from compiled core (`step_predict_cut`) using real admitted vectors."""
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
            self._site_vector(site_idx), read_cut_mask=int(read_cut_mask)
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
        """Read-only 0-bit digest-invariant multi-hop wave planning (`cc_u7_look_ahead`) using real admitted vectors."""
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
            self._site_vector(s_idx), self._site_vector(g_idx), read_cut_mask=int(read_cut_mask)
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

    def inspect_archive_page(self, page_id: int) -> tuple[Any, list[float], list[float], list[int]]:
        """Read compiled `archive.rs:214` page metadata, key, value, and direct provenance sources."""
        if not self._u11_enabled or self._archive_m <= 0:
            raise RuntimeError("Stage-2 archive requires archive_m > 0 (`create_u11(m > 0)`).")
        return self._org.archive_page(int(page_id))

    def reflect_checkpoint_roundtrip(
        self,
        *,
        shift: int = 3,
        q_mat: Sequence[float] | None = None,
        reflect_mode: int = 0,
        decode_mode: int = 1,
    ) -> tuple[str, str, int]:
        """Save and wake the live organism through an orthogonal reflection `Q in O(D)`.

        Supports BOTH signed-permutation (`reflect_mode=0, decode_mode=1`) AND full dense
        `det(Q) = -1` Householder reflection (`reflect_mode=2, decode_mode=3`).
        """
        eff_q = (
            [float(x) for x in q_mat]
            if q_mat is not None
            else (
                _householder_reflection_matrix(self._dim)
                if reflect_mode == 2
                else _signed_permutation_matrix(self._dim, shift=shift)
            )
        )
        digest_before = self.state_digest()
        entries, _ = self._org.books()
        blob = self._org.save_reflected(eff_q, reflect_mode=int(reflect_mode))
        self._org = self._u7.OrganismU7.wake_reflected(
            blob,
            eff_q,
            decode_mode=int(decode_mode),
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


# Clean aliases emphasizing compiled U12 (`create_u11(m > 0)`) as the sole plasticity owner.
PurePhysicsCoreBridge = PurePhysicsU9Bridge
PurePhysicsU12Bridge = PurePhysicsU9Bridge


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
