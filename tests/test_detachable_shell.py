"""Unit tests for the strictly stateless Detachable Language Shell (Weld #2) + Single-Owner U12 Bridge.

Zero bare `assert` statements (`Carbon P2-02`) so `-IB` and `-IBO` execute every check identically.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from coherence_llm.living.detachable_shell import (
    HAS_PYTHON_CLR_LOOP,
    SINGLE_OWNER_PLASTICITY_CORE,
    CoreIntent,
    CoreVerdict,
    DetachableLivingMindSession,
    PurePhysicsU9Bridge,
    PurePhysicsU12Bridge,
    UnpluggedSymbolicShell,
    _extract_first_json_object,
    _norm_label,
    _resolve_core_root_and_lib,
)


def _req(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


class _StaticShellRoutingStub:
    """Strictly non-plastic, zero-CLR lookup stub for offline shell-routing unit tests ONLY."""

    def __init__(self) -> None:
        self._symbols: dict[str, str] = {}
        self._edges: dict[str, str] = {}

    @property
    def backend_name(self) -> str:
        return "static-shell-routing-test-stub"

    def state_digest(self) -> str:
        payload = json.dumps(
            {"symbols": sorted(self._symbols.items()), "edges": sorted(self._edges.items())},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def admit_symbol(self, label: str) -> int:
        k = _norm_label(label)
        if k not in self._symbols:
            self._symbols[k] = label.strip()
        return list(self._symbols.keys()).index(k)

    def teach_fact(self, subject: str, obj: str, *, repeats: int = 3) -> CoreVerdict:
        _ = repeats
        sk, ok = _norm_label(subject), _norm_label(obj)
        self.admit_symbol(subject)
        self.admit_symbol(obj)
        self._edges[sk] = ok
        return CoreVerdict(
            act="LEARNED",
            held=False,
            core_backend=self.backend_name,
            state_digest=self.state_digest(),
            query_subject=self._symbols[sk],
            answer=self._symbols[ok],
            margin=1.0,
        )

    def set_context(self, situation: str) -> CoreVerdict:
        ck = _norm_label(situation)
        self.admit_symbol(situation)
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
        if read_cut_mask != 0 or sk not in self._edges:
            return CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=self.backend_name,
                state_digest=dig,
                query_subject=subject.strip(),
                cut_mask=read_cut_mask,
            )
        return CoreVerdict(
            act="ASSERT",
            held=False,
            core_backend=self.backend_name,
            state_digest=dig,
            query_subject=self._symbols[sk],
            answer=self._symbols[self._edges[sk]],
            margin=1.0,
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
        way = [self._symbols[sk]]
        cur = sk
        seen = {sk}
        while cur != gk and cur in self._edges:
            nxt = self._edges[cur]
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
            margin=1.0,
        )


class _DummyStatelessShell:
    """Mock stateless shell proving zero memory inside shell while paraphrasing freely."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.calls: int = 0

    @property
    def shell_name(self) -> str:
        return self._name

    def parse_utterance(self, user_text: str) -> CoreIntent:
        self.calls += 1
        return UnpluggedSymbolicShell().parse_utterance(user_text)

    def verbalize_verdict(self, user_text: str, verdict: CoreVerdict) -> str:
        self.calls += 1
        if verdict.act == "ASSERT":
            return f"[{self._name}] According to the core, the answer is {verdict.answer}."
        if verdict.act == "PATH":
            return f"[{self._name}] Route: {' -> '.join(verdict.path)}."
        if verdict.act == "HOLD":
            return f"[{self._name}] The Living Mind has not learned that yet and abstains."
        return f"[{self._name}] {verdict.act}"


def test_single_owner_no_python_clr_guard() -> None:
    _req(SINGLE_OWNER_PLASTICITY_CORE is True, "SINGLE_OWNER_PLASTICITY_CORE must be True")
    _req(HAS_PYTHON_CLR_LOOP is False, "HAS_PYTHON_CLR_LOOP must be False")


def test_json_extractor_handles_fences_and_noise() -> None:
    raw = '```json\n{"intent": "TEACH", "subject": "Quorix", "object": "Amber"}\n``` trailing'
    parsed = _extract_first_json_object(raw)
    _req(parsed == {"intent": "TEACH", "subject": "Quorix", "object": "Amber"}, f"Unexpected parse: {parsed}")
    _req(_extract_first_json_object("no json here") is None, "Non-JSON input must return None")


def test_resolve_core_root_prefers_lib_parent_over_legacy_u9(tmp_path: Path, monkeypatch: Any) -> None:
    """`Carbon P2-01`: when `COHERENCE_CORE_LIB` is set, infer `<core_root>` before legacy `U9` root."""
    fake_u12 = tmp_path / "u12_root"
    (fake_u12 / "python").mkdir(parents=True)
    (fake_u12 / "python" / "coherence_u7.py").write_text("# u12", encoding="utf-8")
    (fake_u12 / "target" / "release").mkdir(parents=True)
    fake_lib = fake_u12 / "target" / "release" / "libcoherence_ffi.dylib"
    fake_lib.write_bytes(b"fake")

    fake_u9 = tmp_path / "u9_legacy"
    (fake_u9 / "python").mkdir(parents=True)
    (fake_u9 / "python" / "coherence_u7.py").write_text("# u9", encoding="utf-8")

    for k in ("COHERENCE_CORE_ROOT", "COHERENCE_CORE_U12_ROOT", "COHERENCE_CORE_U10_ROOT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COHERENCE_CORE_LIB", str(fake_lib))
    monkeypatch.setenv("COHERENCE_CORE_U9_ROOT", str(fake_u9))

    chosen_root, chosen_lib = _resolve_core_root_and_lib(enable_u10=True)
    _req(chosen_root.resolve() == fake_u12.resolve(), f"Expected lib parent {fake_u12}, got {chosen_root}")
    _req(chosen_lib.resolve() == fake_lib.resolve(), f"Expected lib {fake_lib}, got {chosen_lib}")


def test_shell_detach_hotswap_and_zero_bit_read_invariance() -> None:
    core = _StaticShellRoutingStub()
    shell_a = _DummyStatelessShell("Shell-A")
    shell_b = _DummyStatelessShell("Shell-B")
    sess = DetachableLivingMindSession(core, shell_a)

    for edge in ("A -> B", "B -> C", "C -> D"):
        r = sess.step(f"TEACH: {edge}")
        _req(r.verdict.act == "LEARNED", f"Teach failed: {r}")

    dig_after_teach = core.state_digest()

    swap1 = sess.detach_shell()
    _req(swap1["zero_bit_invariant"] is True and swap1["state_digest"] == dig_after_teach, "Detach mutated core")

    r_unplugged = sess.step("PLAN: A -> D")
    _req(
        r_unplugged.verdict.act == "PATH"
        and r_unplugged.verdict.path == ("A", "B", "C", "D")
        and r_unplugged.digest_before == dig_after_teach == r_unplugged.digest_after,
        f"Unplugged plan failed: {r_unplugged}",
    )

    swap2 = sess.swap_shell(shell_b)
    _req(swap2["state_digest"] == dig_after_teach, "Swap mutated core")

    r_b = sess.step("ASK: A")
    _req(
        r_b.verdict.act == "ASSERT"
        and r_b.verdict.answer == "B"
        and "Shell-B" in r_b.response_text
        and r_b.digest_after == dig_after_teach,
        f"Shell-B ask failed: {r_b}",
    )

    r_hold = sess.step("ASK: UntaughtMordek")
    _req(
        r_hold.verdict.act == "HOLD"
        and r_hold.verdict.held is True
        and "abstains" in r_hold.response_text
        and r_hold.digest_after == dig_after_teach,
        f"Untaught HOLD failed: {r_hold}",
    )

    r_cut = sess.step("ASK: A", read_cut_mask=1)
    _req(
        r_cut.verdict.act == "HOLD" and r_cut.verdict.held is True and r_cut.digest_after == dig_after_teach,
        f"Cut HOLD failed: {r_cut}",
    )

    r_multi = sess.step_prose("TEACH: D -> E; PLAN: A -> E")
    _req(
        len(r_multi.verdicts) == 2
        and r_multi.verdicts[0].act == "LEARNED"
        and r_multi.verdicts[1].act == "PATH"
        and r_multi.verdicts[1].path == ("A", "B", "C", "D", "E"),
        f"Multi-event prose turn failed: {r_multi}",
    )
    dig_after_e = core.state_digest()

    r_chat = sess.step_prose("Haha thanks, appreciate it!")
    _req(
        r_chat.intents == () and r_chat.verdicts == () and r_chat.digest_before == dig_after_e == r_chat.digest_after,
        f"Small talk mutated core: {r_chat}",
    )

    r_q_failclosed = sess.step_prose("Wait, what is the capital of Australia?")
    _req(
        len(r_q_failclosed.verdicts) == 1
        and r_q_failclosed.verdicts[0].act == "HOLD"
        and r_q_failclosed.verdicts[0].held is True
        and r_q_failclosed.verdicts[0].detail == "unparsed_question_fail_closed"
        and r_q_failclosed.digest_before == dig_after_e == r_q_failclosed.digest_after,
        f"Fail-closed question guard failed: {r_q_failclosed}",
    )


def test_u12_compiled_core_bridge_with_archive_and_householder_if_available() -> None:
    if not (os.environ.get("COHERENCE_CORE_LIB") or os.environ.get("COHERENCE_CORE_ROOT")):
        pytest.skip("COHERENCE_CORE_LIB / COHERENCE_CORE_ROOT not set")

    core = PurePhysicsU12Bridge(
        dim=32,
        v_cap=32,
        sink_cap=4,
        cold_cap=24,
        archive_m=8,
        reserved_revision_slots=2,
        hold_margin=0.05,
        enable_u11=True,
    )
    try:
        _req(core.u11_enabled is True and core.archive_m == 8, "U12 archive_m config mismatch")
        sess = DetachableLivingMindSession(core, _DummyStatelessShell("Shell-A"))
        sess.step("TEACH: Quorix -> Amber")
        sess.step("TEACH: N1 -> N2")
        sess.step("TEACH: N2 -> N3")

        meta0, _, _, _ = core.inspect_archive_page(0)
        _req(int(meta0.hot) == 1 and int(meta0.retired) == 0, f"Unexpected page 0 metadata: {meta0}")

        dig_pre = core.state_digest()
        d_before, d_after, blob_len = core.reflect_checkpoint_roundtrip(reflect_mode=2, decode_mode=3)
        _req(d_before == dig_pre and blob_len > 0 and bool(d_after), "Householder reflection roundtrip failed")

        sess.detach_shell()
        sess.swap_shell(_DummyStatelessShell("Shell-B"))
        _req(sess.step("ASK: Quorix", allow_writes=False).verdict.answer == "Amber", "Post-wake ASK failed")
        _req(
            sess.step("ASK: Quorix", read_cut_mask=core.cut_full_living, allow_writes=False).verdict.held is True,
            "Full living cut did not force HOLD",
        )
        _req(
            sess.step("ASK: NeverTaughtEntity", allow_writes=False).verdict.held is True,
            "Unknown entity did not force HOLD",
        )
    finally:
        core.close()


def test_u12_real_admitted_vectors_overcomplete_site_ge_dim_if_available() -> None:
    """`Astra P1-04`: `PurePhysicsU12Bridge(dim=32, v_cap=48, archive_m=8)` handles `34` real non-one-hot
    admitted vectors (`site >= dim`) across `teach_fact`, `ask_fact`, and `plan_path` with ZERO `IndexError`!"""
    if not (os.environ.get("COHERENCE_CORE_LIB") or os.environ.get("COHERENCE_CORE_ROOT")):
        pytest.skip("COHERENCE_CORE_LIB / COHERENCE_CORE_ROOT not set")

    dim = 32
    n_syms = 34  # Strictly exceeds dim=32 -> exercises site_idx=32 and site_idx=33!
    # Deterministic non-one-hot unit vectors in R^32 (well-separated pseudo-random unit directions)
    vecs: list[list[float]] = []
    for i in range(n_syms):
        raw = [math.sin((i + 1) * (j + 1) * 0.731 + 0.19 * (i + 3)) for j in range(dim)]
        nrm = math.sqrt(sum(x * x for x in raw))
        vecs.append([x / nrm for x in raw])

    core = PurePhysicsU12Bridge(
        dim=dim,
        v_cap=48,
        sink_cap=4,
        cold_cap=40,
        archive_m=8,
        reserved_revision_slots=2,
        hold_margin=0.02,
        enable_u11=True,
    )
    try:
        for i in range(n_syms):
            s_idx = core.admit_symbol(f"sym_{i:02d}", vector=vecs[i])
            _req(s_idx == i, f"Unexpected site_idx {s_idx} for sym_{i:02d}")
            _req(
                max(abs(a - b) for a, b in zip(core._site_vector(s_idx), vecs[i])) < 1e-12,
                f"Stored admitted vector corrupted for sym_{i:02d}",
            )

        # Teach chain crossing `site >= dim` (`sym_30 -> sym_32 -> sym_33`) using real admitted vectors!
        v_t1 = core.teach_fact("sym_30", "sym_32", repeats=4)
        v_t2 = core.teach_fact("sym_32", "sym_33", repeats=4)
        _req(v_t1.act == "LEARNED" and v_t2.act == "LEARNED", "teach_fact failed at site >= dim")

        v_ctx = core.set_context("sym_33")
        _req(v_ctx.act == "CONTEXT_SET", "set_context failed at site >= dim")

        v_ask = core.ask_fact("sym_32")
        _req(
            v_ask.act == "ASSERT" and v_ask.answer == "sym_33",
            f"ask_fact failed on real non-one-hot site>=dim (sym_32 -> sym_33): {v_ask}",
        )

        v_plan = core.plan_path("sym_30", "sym_33")
        _req(
            v_plan.act == "PATH" and v_plan.path == ("sym_30", "sym_32", "sym_33"),
            f"plan_path failed on real non-one-hot site>=dim: {v_plan}",
        )
    finally:
        core.close()


def test_u9_compiled_core_bridge_if_available() -> None:
    u9_root = os.environ.get("COHERENCE_CORE_U9_ROOT")
    if not u9_root or not Path(u9_root).is_dir():
        pytest.skip("COHERENCE_CORE_U9_ROOT not set in environment")

    core = PurePhysicsU9Bridge(core_root=u9_root, dim=32, v_cap=32)
    try:
        sess = DetachableLivingMindSession(core, _DummyStatelessShell("Shell-A"))
        sess.step("TEACH: Quorix -> Amber")
        _req(sess.step("ASK: Quorix", allow_writes=False).verdict.answer == "Amber", "U9 ASK failed")
    finally:
        core.close()
