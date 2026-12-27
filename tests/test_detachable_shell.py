"""Unit tests for the strictly stateless Detachable Language Shell (Weld #2) + Single-Owner U12 Bridge."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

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
)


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
    assert SINGLE_OWNER_PLASTICITY_CORE is True
    assert HAS_PYTHON_CLR_LOOP is False


def test_json_extractor_handles_fences_and_noise() -> None:
    raw = '```json\n{"intent": "TEACH", "subject": "Quorix", "object": "Amber"}\n``` trailing'
    parsed = _extract_first_json_object(raw)
    assert parsed == {"intent": "TEACH", "subject": "Quorix", "object": "Amber"}
    assert _extract_first_json_object("no json here") is None


def test_shell_detach_hotswap_and_zero_bit_read_invariance() -> None:
    core = _StaticShellRoutingStub()
    shell_a = _DummyStatelessShell("Shell-A")
    shell_b = _DummyStatelessShell("Shell-B")
    sess = DetachableLivingMindSession(core, shell_a)

    for edge in ("A -> B", "B -> C", "C -> D"):
        r = sess.step(f"TEACH: {edge}")
        assert r.verdict.act == "LEARNED"

    dig_after_teach = core.state_digest()

    swap1 = sess.detach_shell()
    assert swap1["zero_bit_invariant"] is True
    assert swap1["state_digest"] == dig_after_teach

    r_unplugged = sess.step("PLAN: A -> D")
    assert r_unplugged.verdict.act == "PATH"
    assert r_unplugged.verdict.path == ("A", "B", "C", "D")
    assert r_unplugged.digest_before == dig_after_teach == r_unplugged.digest_after

    swap2 = sess.swap_shell(shell_b)
    assert swap2["state_digest"] == dig_after_teach

    r_b = sess.step("ASK: A")
    assert r_b.verdict.act == "ASSERT" and r_b.verdict.answer == "B"
    assert "Shell-B" in r_b.response_text
    assert r_b.digest_after == dig_after_teach

    r_hold = sess.step("ASK: UntaughtMordek")
    assert r_hold.verdict.act == "HOLD" and r_hold.verdict.held is True
    assert "abstains" in r_hold.response_text
    assert r_hold.digest_after == dig_after_teach

    r_cut = sess.step("ASK: A", read_cut_mask=1)
    assert r_cut.verdict.act == "HOLD" and r_cut.verdict.held is True
    assert r_cut.digest_after == dig_after_teach

    r_multi = sess.step_prose("TEACH: D -> E; PLAN: A -> E")
    assert len(r_multi.verdicts) == 2
    assert r_multi.verdicts[0].act == "LEARNED"
    assert r_multi.verdicts[1].act == "PATH" and r_multi.verdicts[1].path == ("A", "B", "C", "D", "E")
    dig_after_e = core.state_digest()

    r_chat = sess.step_prose("Haha thanks, appreciate it!")
    assert r_chat.intents == () and r_chat.verdicts == ()
    assert r_chat.digest_before == dig_after_e == r_chat.digest_after

    r_q_failclosed = sess.step_prose("Wait, what is the capital of Australia?")
    assert len(r_q_failclosed.verdicts) == 1
    assert r_q_failclosed.verdicts[0].act == "HOLD" and r_q_failclosed.verdicts[0].held is True
    assert r_q_failclosed.verdicts[0].detail == "unparsed_question_fail_closed"
    assert r_q_failclosed.digest_before == dig_after_e == r_q_failclosed.digest_after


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
        assert core.u11_enabled is True
        assert core.archive_m == 8
        sess = DetachableLivingMindSession(core, _DummyStatelessShell("Shell-A"))
        sess.step("TEACH: Quorix -> Amber")
        sess.step("TEACH: N1 -> N2")
        sess.step("TEACH: N2 -> N3")

        meta0, _, _, _ = core.inspect_archive_page(0)
        assert int(meta0.hot) == 1 and int(meta0.retired) == 0

        # Full det(Q) = -1 Householder reflection save/wake parity!
        dig_pre = core.state_digest()
        d_before, d_after, blob_len = core.reflect_checkpoint_roundtrip(reflect_mode=2, decode_mode=3)
        assert d_before == dig_pre
        assert blob_len > 0

        sess.detach_shell()
        sess.swap_shell(_DummyStatelessShell("Shell-B"))
        assert sess.step("ASK: Quorix", allow_writes=False).verdict.answer == "Amber"
        assert sess.step("ASK: Quorix", read_cut_mask=core.cut_full_living, allow_writes=False).verdict.held is True
        assert sess.step("ASK: NeverTaughtEntity", allow_writes=False).verdict.held is True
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
        assert sess.step("ASK: Quorix", allow_writes=False).verdict.answer == "Amber"
    finally:
        core.close()
