"""Unit tests for the strictly stateless Detachable Language Shell (Weld #2)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from coherence_llm.living.detachable_shell import (
    CoreIntent,
    CoreVerdict,
    DetachableLivingMindSession,
    PurePhysicsCLRCore,
    PurePhysicsU9Bridge,
    UnpluggedSymbolicShell,
    _extract_first_json_object,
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


def test_json_extractor_handles_fences_and_noise() -> None:
    raw = '```json\n{"intent": "TEACH", "subject": "Quorix", "object": "Amber"}\n``` trailing'
    parsed = _extract_first_json_object(raw)
    assert parsed == {"intent": "TEACH", "subject": "Quorix", "object": "Amber"}
    assert _extract_first_json_object("no json here") is None


def test_clr_core_detach_hotswap_and_zero_bit_read_invariance() -> None:
    core = PurePhysicsCLRCore()
    shell_a = _DummyStatelessShell("Shell-A")
    shell_b = _DummyStatelessShell("Shell-B")
    sess = DetachableLivingMindSession(core, shell_a)

    # Teach 3-hop chain via Shell A
    for edge in ("A -> B", "B -> C", "C -> D"):
        r = sess.step(f"TEACH: {edge}")
        assert r.verdict.act == "LEARNED"

    dig_after_teach = core.state_digest()

    # Detach Shell A completely -> raw UNPLUGGED symbolic core answers identically with 0-bit drift
    swap1 = sess.detach_shell()
    assert swap1["zero_bit_invariant"] is True
    assert swap1["state_digest"] == dig_after_teach

    r_unplugged = sess.step("PLAN: A -> D")
    assert r_unplugged.verdict.act == "PATH"
    assert r_unplugged.verdict.path == ("A", "B", "C", "D")
    assert r_unplugged.digest_before == dig_after_teach == r_unplugged.digest_after

    # Hot-swap to Shell B -> 100% memory continuity & epistemic HOLD on untaught symbol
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

    # Cut mask forces epistemic HOLD on previously known fact
    r_cut = sess.step("ASK: A", read_cut_mask=1)
    assert r_cut.verdict.act == "HOLD" and r_cut.verdict.held is True
    assert r_cut.digest_after == dig_after_teach

    # Multi-event prose turn + pure small-talk 0-bit digest invariance
    r_multi = sess.step_prose("TEACH: D -> E; PLAN: A -> E")
    assert len(r_multi.verdicts) == 2
    assert r_multi.verdicts[0].act == "LEARNED"
    assert r_multi.verdicts[1].act == "PATH" and r_multi.verdicts[1].path == ("A", "B", "C", "D", "E")
    dig_after_e = core.state_digest()

    r_chat = sess.step_prose("Haha thanks, appreciate it!")
    assert r_chat.intents == () and r_chat.verdicts == ()
    assert r_chat.digest_before == dig_after_e == r_chat.digest_after

    # Fail-closed question guard: an unparsed question MUST emit HOLD (never fall through to CHAT!)
    r_q_failclosed = sess.step_prose("Wait, what is the capital of Australia?")
    assert len(r_q_failclosed.verdicts) == 1
    assert r_q_failclosed.verdicts[0].act == "HOLD" and r_q_failclosed.verdicts[0].held is True
    assert r_q_failclosed.verdicts[0].detail == "unparsed_question_fail_closed"
    assert r_q_failclosed.digest_before == dig_after_e == r_q_failclosed.digest_after


def test_u9_compiled_core_bridge_if_available() -> None:
    u9_root = os.environ.get("COHERENCE_CORE_U9_ROOT")
    if not u9_root or not Path(u9_root).is_dir():
        pytest.skip("COHERENCE_CORE_U9_ROOT not set in environment")

    core = PurePhysicsU9Bridge(core_root=u9_root, dim=32, v_cap=32)
    try:
        sess = DetachableLivingMindSession(core, _DummyStatelessShell("Shell-A"))
        sess.step("TEACH: Quorix -> Amber")
        sess.step("TEACH: N1 -> N2")
        sess.step("TEACH: N2 -> N3")
        sess.step("TEACH: N3 -> N4")

        # Situation-dependent disambiguation
        for _ in range(2):
            sess.step("CONTEXT: NorthMode")
            sess.step("TEACH: BeaconX -> Alpha", teach_repeats=1)
            sess.step("CONTEXT: SouthMode")
            sess.step("TEACH: BeaconX -> Beta", teach_repeats=1)

        dig_pre = core.state_digest()

        # Orthogonal frame reflection save/wake MUST preserve exact 0-bit digest!
        d_before, d_after, blob_len = core.reflect_checkpoint_roundtrip(shift=3)
        assert d_before == dig_pre == d_after
        assert blob_len > 0

        # Hot-swap to Shell-B after detach + orthogonal reflection!
        sess.detach_shell()
        sess.swap_shell(_DummyStatelessShell("Shell-B"))

        r_fact = sess.step("ASK: Quorix")
        assert r_fact.verdict.act == "ASSERT" and r_fact.verdict.answer == "Amber"
        assert r_fact.digest_after == dig_pre

        # Causal cut CC_U7_CUT_FULL_LIVING forces HOLD!
        r_cut = sess.step("ASK: Quorix", read_cut_mask=core.cut_full_living)
        assert r_cut.verdict.act == "HOLD" and r_cut.verdict.held is True

        # Pure-physics 3-hop look_ahead!
        r_plan = sess.step("PLAN: N1 -> N4")
        assert r_plan.verdict.act == "PATH"
        assert r_plan.verdict.path == ("N1", "N2", "N3", "N4")
        assert r_plan.digest_after == dig_pre

        # Untaught entity -> HOLD with 0-bit digest mutation!
        r_unk = sess.step("ASK: NeverTaughtEntity")
        assert r_unk.verdict.act == "HOLD" and r_unk.verdict.held is True
        assert r_unk.digest_after == dig_pre

        # Situation switching vs CC_U7_CUT_SITUATION!
        sess.step("CONTEXT: NorthMode")
        r_north = sess.step("ASK: BeaconX")
        assert r_north.verdict.act == "ASSERT" and r_north.verdict.answer == "Alpha"

        sess.step("CONTEXT: SouthMode")
        r_south = sess.step("ASK: BeaconX")
        assert r_south.verdict.act == "ASSERT" and r_south.verdict.answer == "Beta"

        sess.step("CONTEXT: NorthMode")
        r_north_cut = sess.step("ASK: BeaconX", read_cut_mask=core.cut_situation)
        assert r_north_cut.verdict.answer != "Alpha" or r_north_cut.verdict.held is True
    finally:
        core.close()


def test_u10_compiled_core_bridge_if_available() -> None:
    u10_root = os.environ.get("COHERENCE_CORE_U10_ROOT")
    if not u10_root or not Path(u10_root).is_dir():
        pytest.skip("COHERENCE_CORE_U10_ROOT not set in environment")

    core = PurePhysicsU9Bridge(
        core_root=u10_root,
        dim=32,
        v_cap=32,
        hold_margin=0.05,
        enable_u10=True,
    )
    try:
        assert core.u10_enabled is True
        assert core.blob_magic == "CCU7BLBH"
        sess = DetachableLivingMindSession(core, _DummyStatelessShell("Shell-A"))
        sess.step("TEACH: Quorix -> Amber")
        sess.step("TEACH: N1 -> N2")
        sess.step("TEACH: N2 -> N3")
        sess.step("TEACH: N3 -> N4")

        dig_pre = core.state_digest()
        d_before, d_after, blob_len = core.reflect_checkpoint_roundtrip(shift=3)
        assert d_before == dig_pre == d_after
        assert blob_len > 0

        sess.detach_shell()
        sess.swap_shell(_DummyStatelessShell("Shell-B"))
        assert sess.step("ASK: Quorix", allow_writes=False).verdict.answer == "Amber"
        assert sess.step("PLAN: N1 -> N4", allow_writes=False).verdict.path == ("N1", "N2", "N3", "N4")
        assert sess.step("ASK: Quorix", read_cut_mask=core.cut_full_living, allow_writes=False).verdict.held is True

        # Exercise U10 begin_episode + silence HOLD
        core.begin_episode(0)
        assert core.state_digest() != dig_pre
        r_unk = sess.step("ASK: NeverTaughtEntity", allow_writes=False)
        assert r_unk.verdict.act == "HOLD" and r_unk.verdict.held is True
    finally:
        core.close()
