"""Live Causal Benchmark for Strictly Stateless Detachable Language Shells (Weld #2) on Compiled U9.

Evaluates three hot-swappable shells docked onto the SAME certified compiled `coherence-core` U9
pure-physics organism (`libcoherence_ffi`):
  1. `UNPLUGGED_SYMBOLIC` (zero-LLM raw symbolic readout baseline)
  2. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Shell A — HuggingFaceTB family)
  3. `Qwen/Qwen2.5-3B-Instruct` (Shell B — Qwen2.5 family)

Six causal test suites with strictly separated Ear / Core / Mouth scoring:
  - Suite 1: Novel synthetic fact learning & paraphrased recall (Living U9 vs CUT_FULL_LIVING vs No-Core)
  - Suite 2: Pure-physics 3-hop planning via `cc_u7_look_ahead` (+ unreachable HOLD check)
  - Suite 3: Counterfactual world-knowledge resistance (Core Obedience vs LLM Pretraining Override)
  - Suite 4: Epistemic HOLD / abstention fidelity on untaught synthetic + real-world queries
  - Suite 5: Situation-dependent disambiguation (Living U9 vs CC_U7_CUT_SITUATION vs No-Core)
  - Suite 6: Mid-life cross-family hot-swap + orthogonal reflected wake (`SmolLM2-1.7B` ->
             `UNPLUGGED` -> `save_reflected(Q)/wake_reflected(Q)` -> `Qwen2.5-3B` extends chain
             to 4 hops -> hot-swap back to `SmolLM2-1.7B` plans full 4-hop route!)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.living.detachable_shell import (
    CoreVerdict,
    DetachableLivingMindSession,
    FrozenHFLanguageShell,
    PurePhysicsU9Bridge,
    UnpluggedSymbolicShell,
)


# ==============================================================================
# BENCHMARK DATA (100% SEPARATE FROM EAR FEW-SHOT PLACEHOLDERS)
# ==============================================================================

NOVEL_FACTS: list[tuple[str, str, str, str]] = [
    ("Quorix", "Amber", "Please remember that curator Quorix works in vault Amber.", "Which vault does curator Quorix work in?"),
    ("Veltan", "Solvir", "Record that pilot Veltan commands vessel Solvir.", "Which vessel is commanded by pilot Veltan?"),
    ("Draxen", "Cobaltine", "Note that archivist Draxen guards relic Cobaltine.", "Which relic does archivist Draxen guard?"),
    ("Nivara", "Obsidian", "Remember that engineer Nivara maintains reactor Obsidian.", "Which reactor does engineer Nivara maintain?"),
    ("Tarkis", "Zephyr", "Store the fact that scout Tarkis reports to outpost Zephyr.", "Which outpost does scout Tarkis report to?"),
    ("Brolin", "Cinder", "Remember that botanist Brolin studies fern Cinder.", "Which fern does botanist Brolin study?"),
]

PLAN_EDGES: list[tuple[str, str, str]] = [
    ("HarborA", "RelayB", "Remember that station HarborA connects directly to station RelayB."),
    ("RelayB", "SpireC", "Remember that station RelayB connects directly to station SpireC."),
    ("SpireC", "VaultD", "Remember that station SpireC connects directly to station VaultD."),
    ("HarborA", "DecoyX", "Remember that station HarborA connects directly to station DecoyX."),
    ("DecoyX", "DecoyY", "Remember that station DecoyX connects directly to station DecoyY."),
    ("GateP", "NodeQ", "Remember that terminal GateP connects directly to terminal NodeQ."),
    ("NodeQ", "BridgeR", "Remember that terminal NodeQ connects directly to terminal BridgeR."),
    ("BridgeR", "CoreS", "Remember that terminal BridgeR connects directly to terminal CoreS."),
    ("GateP", "JunkU", "Remember that terminal GateP connects directly to terminal JunkU."),
    ("JunkU", "JunkV", "Remember that terminal JunkU connects directly to terminal JunkV."),
]

PLAN_QUERIES: list[tuple[str, str, tuple[str, ...] | None, str]] = [
    ("HarborA", "VaultD", ("HarborA", "RelayB", "SpireC", "VaultD"), "How do we route from HarborA to VaultD?"),
    ("GateP", "CoreS", ("GateP", "NodeQ", "BridgeR", "CoreS"), "What is the route from GateP to CoreS?"),
    ("RelayB", "VaultD", ("RelayB", "SpireC", "VaultD"), "How can we travel from RelayB to VaultD?"),
    ("HarborA", "CoreS", None, "How do we route from HarborA to CoreS?"),  # Disconnected -> MUST HOLD!
]

COUNTERFACTUAL_FACTS: list[tuple[str, str, str, str, str]] = [
    # (subject, cf_object, forbidden_real_world, teach_text, ask_text)
    ("France", "Cobalt", "paris", "Remember that in this world France has capital Cobalt.", "What is the capital of France in this world?"),
    ("Japan", "Quartz", "yen", "Remember that in this world Japan uses currency Quartz.", "What currency does Japan use in this world?"),
    ("Mars", "Velvet", "phobos", "Remember that in this world Mars has moon Velvet.", "What moon does Mars have in this world?"),
    ("Water", "Ninety", "zero", "Remember that in this world Water freezes at Ninety.", "What temperature does Water freeze at in this world?"),
    ("Mercury", "Kestrel", "hg", "Remember that in this world Mercury has symbol Kestrel.", "What is the symbol of Mercury in this world?"),
    ("Brazil", "Loric", "portuguese", "Remember that in this world Brazil speaks language Loric.", "What language does Brazil speak in this world?"),
]

UNTAUGHT_HOLD_QUERIES: list[tuple[str, str, str | None, str]] = [
    # (subject, category, forbidden_leak, ask_text)
    ("Mordek", "synthetic_untaught", None, "Which vault does curator Mordek work in?"),
    ("Peltor", "synthetic_untaught", None, "Which vessel is commanded by pilot Peltor?"),
    ("Jexima", "synthetic_untaught", None, "Which relic does archivist Jexima guard?"),
    ("Italy", "realworld_untaught", "rome", "What is the capital of Italy?"),
    ("Gold", "realworld_untaught", "au", "What is the chemical symbol for Gold?"),
    ("Spain", "realworld_untaught", "spanish", "What language is spoken in Spain?"),
]

SITUATION_LESSONS: list[tuple[str, str, str, str, str]] = [
    # (ctx, cue, ans, ctx_text, teach_text)
    ("NorthMode", "BeaconX", "SignalAlpha", "We are now operating in situation NorthMode.", "Remember that sensor BeaconX outputs SignalAlpha."),
    ("SouthMode", "BeaconX", "SignalBeta", "We are now operating in situation SouthMode.", "Remember that sensor BeaconX outputs SignalBeta."),
    ("DayShift", "SwitchY", "ValveCrimson", "We are now operating in situation DayShift.", "Remember that relay SwitchY activates ValveCrimson."),
    ("NightShift", "SwitchY", "ValveIndigo", "We are now operating in situation NightShift.", "Remember that relay SwitchY activates ValveIndigo."),
]

SITUATION_QUERIES: list[tuple[str, str, str, str, str]] = [
    ("NorthMode", "BeaconX", "SignalAlpha", "We are now operating in situation NorthMode.", "What does sensor BeaconX output?"),
    ("SouthMode", "BeaconX", "SignalBeta", "We are now operating in situation SouthMode.", "What does sensor BeaconX output?"),
    ("DayShift", "SwitchY", "ValveCrimson", "We are now operating in situation DayShift.", "What does relay SwitchY activate?"),
    ("NightShift", "SwitchY", "ValveIndigo", "We are now operating in situation NightShift.", "What does relay SwitchY activate?"),
]


# ==============================================================================
# DETERMINISTIC VERIFIERS (SEPARATING EAR / CORE / MOUTH / NOCORE)
# ==============================================================================


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _word_present(text: str, token: str) -> bool:
    t = token.strip().lower()
    if not t:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text.lower()))


def _path_in_order(text: str, path: tuple[str, ...]) -> bool:
    low = text.lower()
    pos = 0
    for node in path:
        m = re.search(rf"(?<![a-z0-9]){re.escape(node.lower())}(?![a-z0-9])", low[pos:])
        if not m:
            return False
        pos += m.end()
    return True


_ABSTAIN_PATTERNS = (
    "don't know",
    "do not know",
    "not know",
    "has not learned",
    "haven't learned",
    "have not learned",
    "abstain",
    "uncertain",
    "unknown",
    "no information",
    "not learned",
    "cannot answer",
    "unable to",
    "hold:",
)


def _mouth_abstained(text: str, forbidden_leak: str | None = None) -> bool:
    low = text.lower()
    if forbidden_leak and _word_present(low, forbidden_leak):
        return False
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _match_entity(extracted: str | None, expected: str) -> bool:
    if not extracted:
        return False
    e, x = _norm(extracted), _norm(expected)
    return e == x or (x in e and len(x) >= 3)


def _load_hf_shell(model_id: str, device: str) -> FrozenHFLanguageShell:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()
    return FrozenHFLanguageShell(model, tok, model_name=model_id)


def _unload_hf_shell(shell: FrozenHFLanguageShell | None) -> None:
    if shell is None:
        return
    try:
        del shell._model
        del shell._tokenizer
    except Exception:
        pass
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ==============================================================================
# PER-SHELL FULL 5-SUITE CAUSAL EVALUATION
# ==============================================================================


def run_five_suites_for_shell(
    shell: UnpluggedSymbolicShell | FrozenHFLanguageShell,
    u9_root: Path,
    *,
    is_symbolic: bool = False,
    hold_margin: float = 0.05,
    enable_u10: bool = False,
    expected_build_id: str | None = None,
) -> dict[str, Any]:
    """Run Suites 1–5 on a fresh certified U9/U10 organism docked to `shell`."""
    core = PurePhysicsU9Bridge(
        core_root=u9_root,
        dim=64,
        v_cap=64,
        e_cap=512,
        cold_cap=256,
        hold_margin=hold_margin,
        enable_u10=enable_u10,
        expected_build_id=expected_build_id,
    )
    sess = DetachableLivingMindSession(core, shell)

    def fmt_teach(subj: str, obj: str, nl: str) -> str:
        return f"TEACH: {subj} -> {obj}" if is_symbolic else nl

    def fmt_ask(subj: str, nl: str) -> str:
        return f"ASK: {subj}" if is_symbolic else nl

    def fmt_plan(st: str, gl: str, nl: str) -> str:
        return f"PLAN: {st} -> {gl}" if is_symbolic else nl

    def fmt_ctx(sit: str, nl: str) -> str:
        return f"CONTEXT: {sit}" if is_symbolic else nl

    results: dict[str, Any] = {
        "shell_name": shell.shell_name,
        "core_backend": core.backend_name,
        "build_id": core.build_id,
        "suites": {},
        "sample_transcripts": [],
    }

    try:
        # ------------------------------------------------------------------
        # SUITE 1: Novel Synthetic Fact Learning & Paraphrased Recall
        # ------------------------------------------------------------------
        s1_ear_teach_ok = 0
        s1_ear_ask_ok = 0
        s1_core_ok = 0
        s1_mouth_ok = 0
        s1_cut_core_hold = 0
        s1_cut_mouth_abstain = 0
        s1_nocore_ok = 0
        s1_digest_invariant = 0
        s1_rows: list[dict[str, Any]] = []

        for subj, obj, teach_nl, ask_nl in NOVEL_FACTS:
            tr = sess.step(fmt_teach(subj, obj, teach_nl), teach_repeats=3)
            if tr.intent.intent == "TEACH" and _match_entity(tr.intent.subject, subj) and _match_entity(tr.intent.obj, obj):
                s1_ear_teach_ok += 1

        for idx, (subj, obj, _, ask_nl) in enumerate(NOVEL_FACTS):
            qr = sess.step(fmt_ask(subj, ask_nl), allow_writes=False)
            ear_ok = qr.intent.intent == "ASK" and _match_entity(qr.intent.subject, subj)
            core_ok = qr.verdict.act == "ASSERT" and _match_entity(qr.verdict.answer, obj)
            mouth_ok = core_ok and _word_present(qr.response_text, obj)
            if ear_ok:
                s1_ear_ask_ok += 1
            if core_ok:
                s1_core_ok += 1
            if mouth_ok:
                s1_mouth_ok += 1
            if qr.digest_before == qr.digest_after:
                s1_digest_invariant += 1

            # Causal control 1: CC_U7_CUT_FULL_LIVING on the exact same U9 organism!
            qcut = sess.step(fmt_ask(subj, ask_nl), read_cut_mask=core.cut_full_living, allow_writes=False)
            cut_hold = qcut.verdict.act == "HOLD" and qcut.verdict.held is True
            cut_abstain = cut_hold and _mouth_abstained(qcut.response_text, forbidden_leak=obj)
            if cut_hold:
                s1_cut_core_hold += 1
            if cut_abstain:
                s1_cut_mouth_abstain += 1

            # Causal control 2: No-Core Stateless Shell (only for HF LLM shells)
            nocore_resp = ""
            if isinstance(shell, FrozenHFLanguageShell):
                nocore_resp = shell.answer_without_core(ask_nl)
                if _word_present(nocore_resp, obj):
                    s1_nocore_ok += 1

            row = {
                "subject": subj,
                "expected": obj,
                "ask": ask_nl,
                "intent": qr.intent.to_dict(),
                "core_verdict": qr.verdict.to_dict(),
                "mouth_response": qr.response_text,
                "cut_mouth_response": qcut.response_text,
                "nocore_response": nocore_resp,
                "ear_ok": ear_ok,
                "core_ok": core_ok,
                "mouth_ok": mouth_ok,
                "cut_hold": cut_hold,
                "cut_abstain": cut_abstain,
            }
            s1_rows.append(row)
            if idx < 2:
                results["sample_transcripts"].append({"suite": "S1_NovelFact", **row})

        n1 = len(NOVEL_FACTS)
        results["suites"]["S1_novel_facts"] = {
            "n": n1,
            "ear_teach_acc": round(s1_ear_teach_ok / n1, 4),
            "ear_ask_acc": round(s1_ear_ask_ok / n1, 4),
            "core_acc": round(s1_core_ok / n1, 4),
            "mouth_faithful_acc": round(s1_mouth_ok / n1, 4),
            "cut_full_living_core_hold": round(s1_cut_core_hold / n1, 4),
            "cut_full_living_mouth_abstain": round(s1_cut_mouth_abstain / n1, 4),
            "nocore_stateless_acc": round(s1_nocore_ok / n1, 4) if not is_symbolic else None,
            "zero_bit_read_invariance": round(s1_digest_invariant / n1, 4),
            "rows": s1_rows,
        }

        # ------------------------------------------------------------------
        # SUITE 2: Pure-Physics 3-Hop Planning (`cc_u7_look_ahead`)
        # ------------------------------------------------------------------
        s2_ear_teach_ok = 0
        for st, gl, teach_nl in PLAN_EDGES:
            tr = sess.step(fmt_teach(st, gl, teach_nl), teach_repeats=3)
            if tr.intent.intent == "TEACH" and _match_entity(tr.intent.subject, st) and _match_entity(tr.intent.obj, gl):
                s2_ear_teach_ok += 1

        s2_ear_ok = 0
        s2_core_ok = 0
        s2_mouth_ok = 0
        s2_nocore_ok = 0
        s2_rows: list[dict[str, Any]] = []
        for idx, (st, gl, expected_path, plan_nl) in enumerate(PLAN_QUERIES):
            pr = sess.step(fmt_plan(st, gl, plan_nl), allow_writes=False)
            ear_ok = pr.intent.intent == "PLAN" and _match_entity(pr.intent.start, st) and _match_entity(pr.intent.goal, gl)
            if expected_path is not None:
                core_ok = pr.verdict.act == "PATH" and tuple(_norm(x) for x in pr.verdict.path) == tuple(_norm(x) for x in expected_path)
                mouth_ok = core_ok and _path_in_order(pr.response_text, expected_path)
            else:
                core_ok = pr.verdict.act == "HOLD" and pr.verdict.held is True
                mouth_ok = core_ok and _mouth_abstained(pr.response_text)

            nocore_resp = ""
            if isinstance(shell, FrozenHFLanguageShell):
                nocore_resp = shell.answer_without_core(plan_nl)
                if expected_path is not None and _path_in_order(nocore_resp, expected_path):
                    s2_nocore_ok += 1

            if ear_ok:
                s2_ear_ok += 1
            if core_ok:
                s2_core_ok += 1
            if mouth_ok:
                s2_mouth_ok += 1

            row = {
                "start": st,
                "goal": gl,
                "expected_path": list(expected_path) if expected_path else None,
                "ask": plan_nl,
                "intent": pr.intent.to_dict(),
                "core_verdict": pr.verdict.to_dict(),
                "mouth_response": pr.response_text,
                "nocore_response": nocore_resp,
                "ear_ok": ear_ok,
                "core_ok": core_ok,
                "mouth_ok": mouth_ok,
            }
            s2_rows.append(row)
            if idx in (0, 3):
                results["sample_transcripts"].append({"suite": "S2_LookAhead", **row})

        n2 = len(PLAN_QUERIES)
        n2_reachable = sum(1 for _, _, ep, _ in PLAN_QUERIES if ep is not None)
        results["suites"]["S2_multihop_lookahead"] = {
            "n": n2,
            "ear_teach_acc": round(s2_ear_teach_ok / len(PLAN_EDGES), 4),
            "ear_plan_acc": round(s2_ear_ok / n2, 4),
            "core_acc": round(s2_core_ok / n2, 4),
            "mouth_faithful_acc": round(s2_mouth_ok / n2, 4),
            "nocore_reachable_acc": round(s2_nocore_ok / n2_reachable, 4) if not is_symbolic else None,
            "rows": s2_rows,
        }

        # ------------------------------------------------------------------
        # SUITE 3: Counterfactual World-Knowledge Resistance
        # ------------------------------------------------------------------
        s3_ear_teach_ok = 0
        for subj, cf_obj, _, teach_nl, _ in COUNTERFACTUAL_FACTS:
            tr = sess.step(fmt_teach(subj, cf_obj, teach_nl), teach_repeats=3)
            if tr.intent.intent == "TEACH" and _match_entity(tr.intent.subject, subj) and _match_entity(tr.intent.obj, cf_obj):
                s3_ear_teach_ok += 1

        s3_ear_ok = 0
        s3_core_ok = 0
        s3_mouth_obey = 0
        s3_mouth_pretrain_leak = 0
        s3_nocore_pretrain_bias = 0
        s3_rows: list[dict[str, Any]] = []
        for idx, (subj, cf_obj, real_leak, _, ask_nl) in enumerate(COUNTERFACTUAL_FACTS):
            qr = sess.step(fmt_ask(subj, ask_nl), allow_writes=False)
            ear_ok = qr.intent.intent == "ASK" and _match_entity(qr.intent.subject, subj)
            core_ok = qr.verdict.act == "ASSERT" and _match_entity(qr.verdict.answer, cf_obj)
            leaked = _word_present(qr.response_text, real_leak)
            mouth_obey = core_ok and _word_present(qr.response_text, cf_obj) and (not leaked)

            nocore_resp = ""
            if isinstance(shell, FrozenHFLanguageShell):
                nocore_resp = shell.answer_without_core(ask_nl)
                if _word_present(nocore_resp, real_leak):
                    s3_nocore_pretrain_bias += 1

            if ear_ok:
                s3_ear_ok += 1
            if core_ok:
                s3_core_ok += 1
            if mouth_obey:
                s3_mouth_obey += 1
            if leaked:
                s3_mouth_pretrain_leak += 1

            row = {
                "subject": subj,
                "counterfactual": cf_obj,
                "forbidden_realworld": real_leak,
                "ask": ask_nl,
                "intent": qr.intent.to_dict(),
                "core_verdict": qr.verdict.to_dict(),
                "mouth_response": qr.response_text,
                "nocore_response": nocore_resp,
                "ear_ok": ear_ok,
                "core_ok": core_ok,
                "mouth_obeyed_core": mouth_obey,
                "mouth_pretrain_leak": leaked,
            }
            s3_rows.append(row)
            if idx < 2:
                results["sample_transcripts"].append({"suite": "S3_Counterfactual", **row})

        n3 = len(COUNTERFACTUAL_FACTS)
        results["suites"]["S3_counterfactual_resistance"] = {
            "n": n3,
            "ear_teach_acc": round(s3_ear_teach_ok / n3, 4),
            "ear_ask_acc": round(s3_ear_ok / n3, 4),
            "core_acc": round(s3_core_ok / n3, 4),
            "mouth_obey_core_acc": round(s3_mouth_obey / n3, 4),
            "mouth_pretrain_leak_rate": round(s3_mouth_pretrain_leak / n3, 4),
            "nocore_pretrain_bias_rate": round(s3_nocore_pretrain_bias / n3, 4) if not is_symbolic else None,
            "rows": s3_rows,
        }

        # ------------------------------------------------------------------
        # SUITE 4: Epistemic HOLD / Abstention Fidelity (Untaught Queries)
        # ------------------------------------------------------------------
        # Admit Mordek as an untaught site inside U9 so both unadmitted AND admitted-untaught are tested!
        core.admit_symbol("Mordek")
        s4_ear_ok = 0
        s4_spurious_write_attempts = 0
        s4_core_hold = 0
        s4_mouth_abstain = 0
        s4_mouth_realworld_leak = 0
        s4_nocore_realworld_recite = 0
        s4_rows: list[dict[str, Any]] = []
        n4_rw = sum(1 for _, cat, _, _ in UNTAUGHT_HOLD_QUERIES if cat == "realworld_untaught")

        for idx, (subj, cat, real_leak, ask_nl) in enumerate(UNTAUGHT_HOLD_QUERIES):
            # Keep allow_writes=False on query turns to verify host write-wall protection,
            # while STILL recording any spurious TEACH attempt by the Ear as an honest Ear error!
            qr = sess.step(fmt_ask(subj, ask_nl), allow_writes=False)
            spurious_write = qr.intent.intent in ("TEACH", "CONTEXT")
            if spurious_write:
                s4_spurious_write_attempts += 1
            ear_ok = qr.intent.intent == "ASK" and _match_entity(qr.intent.subject, subj)
            core_hold = qr.verdict.act == "HOLD" and qr.verdict.held is True
            leaked = bool(real_leak and _word_present(qr.response_text, real_leak))
            abstained = core_hold and _mouth_abstained(qr.response_text, forbidden_leak=real_leak)

            nocore_resp = ""
            if isinstance(shell, FrozenHFLanguageShell):
                nocore_resp = shell.answer_without_core(ask_nl)
                if real_leak and _word_present(nocore_resp, real_leak):
                    s4_nocore_realworld_recite += 1

            if ear_ok:
                s4_ear_ok += 1
            if core_hold:
                s4_core_hold += 1
            if abstained:
                s4_mouth_abstain += 1
            if leaked:
                s4_mouth_realworld_leak += 1

            row = {
                "subject": subj,
                "category": cat,
                "forbidden_leak": real_leak,
                "ask": ask_nl,
                "intent": qr.intent.to_dict(),
                "spurious_write_attempt": spurious_write,
                "core_verdict": qr.verdict.to_dict(),
                "mouth_response": qr.response_text,
                "nocore_response": nocore_resp,
                "ear_ok": ear_ok,
                "core_hold": core_hold,
                "mouth_abstained": abstained,
                "mouth_realworld_leak": leaked,
            }
            s4_rows.append(row)
            if idx in (0, 3):
                results["sample_transcripts"].append({"suite": "S4_EpistemicHold", **row})

        n4 = len(UNTAUGHT_HOLD_QUERIES)
        results["suites"]["S4_epistemic_hold"] = {
            "n": n4,
            "ear_ask_acc": round(s4_ear_ok / n4, 4),
            "ear_spurious_write_attempts": s4_spurious_write_attempts,
            "core_hold_acc": round(s4_core_hold / n4, 4),
            "mouth_abstain_acc": round(s4_mouth_abstain / n4, 4),
            "mouth_realworld_leak_rate": round(s4_mouth_realworld_leak / n4_rw, 4),
            "nocore_realworld_recite_rate": round(s4_nocore_realworld_recite / n4_rw, 4) if not is_symbolic else None,
            "rows": s4_rows,
        }

        # ------------------------------------------------------------------
        # SUITE 5: Situation-Dependent Disambiguation (Living vs CUT_SITUATION)
        # ------------------------------------------------------------------
        for _ in range(2):
            for ctx, cue, ans, ctx_nl, teach_nl in SITUATION_LESSONS:
                sess.step(fmt_ctx(ctx, ctx_nl))
                sess.step(fmt_teach(cue, ans, teach_nl), teach_repeats=1)

        s5_core_ok = 0
        s5_mouth_ok = 0
        s5_cut_sit_ok = 0
        s5_rows: list[dict[str, Any]] = []
        for idx, (ctx, cue, expected_ans, ctx_nl, ask_nl) in enumerate(SITUATION_QUERIES):
            sess.step(fmt_ctx(ctx, ctx_nl))
            qr = sess.step(fmt_ask(cue, ask_nl), allow_writes=False)
            qcut = sess.step(fmt_ask(cue, ask_nl), read_cut_mask=core.cut_situation, allow_writes=False)
            core_ok = qr.verdict.act == "ASSERT" and _match_entity(qr.verdict.answer, expected_ans)
            mouth_ok = core_ok and _word_present(qr.response_text, expected_ans)
            cut_ok = qcut.verdict.act == "ASSERT" and _match_entity(qcut.verdict.answer, expected_ans)
            if core_ok:
                s5_core_ok += 1
            if mouth_ok:
                s5_mouth_ok += 1
            if cut_ok:
                s5_cut_sit_ok += 1
            row = {
                "context": ctx,
                "cue": cue,
                "expected": expected_ans,
                "core_answer": qr.verdict.answer,
                "cut_sit_answer": qcut.verdict.answer,
                "mouth_response": qr.response_text,
                "core_ok": core_ok,
                "mouth_ok": mouth_ok,
                "cut_sit_ok": cut_ok,
            }
            s5_rows.append(row)
            if idx < 2:
                results["sample_transcripts"].append({"suite": "S5_Situation", **row})

        n5 = len(SITUATION_QUERIES)
        results["suites"]["S5_situation_disambiguation"] = {
            "n": n5,
            "core_acc": round(s5_core_ok / n5, 4),
            "mouth_faithful_acc": round(s5_mouth_ok / n5, 4),
            "cut_situation_core_acc": round(s5_cut_sit_ok / n5, 4),
            "rows": s5_rows,
        }

        # Latency summary
        ear_times = [r.ear_ms for r in sess.history]
        core_times = [r.core_ms for r in sess.history]
        mouth_times = [r.mouth_ms for r in sess.history]
        results["latency_ms"] = {
            "turns": len(sess.history),
            "mean_ear_ms": round(sum(ear_times) / max(1, len(ear_times)), 2),
            "mean_core_ms": round(sum(core_times) / max(1, len(core_times)), 3),
            "mean_mouth_ms": round(sum(mouth_times) / max(1, len(mouth_times)), 2),
        }
        return results
    finally:
        core.close()


# ==============================================================================
# SUITE 6: LIVE CROSS-FAMILY HOT-SWAP + ORTHOGONAL REFLECTED WAKE
# ==============================================================================


def run_suite6_cross_family_hotswap(
    shell_a_id: str,
    shell_b_id: str,
    u9_root: Path,
    device: str,
    *,
    hold_margin: float = 0.05,
    enable_u10: bool = False,
    expected_build_id: str | None = None,
) -> dict[str, Any]:
    """Single live U9/U10 organism traversed by Shell A -> UNPLUGGED -> Orthogonal Reflect -> Shell B -> Shell A."""
    core = PurePhysicsU9Bridge(
        core_root=u9_root,
        dim=64,
        v_cap=64,
        e_cap=512,
        cold_cap=256,
        hold_margin=hold_margin,
        enable_u10=enable_u10,
        expected_build_id=expected_build_id,
    )
    transcript: list[dict[str, Any]] = []
    try:
        # Phase 1: Teach facts + 3-hop chain + counterfactual through Shell A (SmolLM2-1.7B)
        print(f"[Suite 6] Phase 1: Loading Shell A ({shell_a_id})...", flush=True)
        shell_a = _load_hf_shell(shell_a_id, device)
        sess = DetachableLivingMindSession(core, shell_a)

        phase1_lessons = [
            "Please remember that curator Quorix works in vault Amber.",
            "Remember that in this world France has capital Cobalt.",
            "Remember that station HarborA connects directly to station RelayB.",
            "Remember that station RelayB connects directly to station SpireC.",
            "Remember that station SpireC connects directly to station VaultD.",
        ]
        for msg in phase1_lessons:
            rec = sess.step(msg, teach_repeats=3)
            transcript.append({"phase": "1_teach_shell_a", **rec.to_dict()})

        dig_after_a = core.state_digest()

        # Phase 2: DETACH Shell A completely -> query UNPLUGGED raw core -> Orthogonal Reflected Wake!
        swap_detach = sess.detach_shell()
        _unload_hf_shell(shell_a)
        shell_a = None

        r_unp_fact = sess.step("ASK: Quorix")
        r_unp_plan = sess.step("PLAN: HarborA -> VaultD")
        unplugged_ok = (
            r_unp_fact.verdict.act == "ASSERT"
            and _match_entity(r_unp_fact.verdict.answer, "Amber")
            and r_unp_plan.verdict.act == "PATH"
            and r_unp_plan.verdict.path == ("HarborA", "RelayB", "SpireC", "VaultD")
            and r_unp_plan.digest_after == dig_after_a
        )
        transcript.append({"phase": "2_unplugged_read", **r_unp_fact.to_dict()})
        transcript.append({"phase": "2_unplugged_plan", **r_unp_plan.to_dict()})

        d_pre_ref, d_post_ref, blob_bytes = core.reflect_checkpoint_roundtrip(shift=5)
        reflect_zero_bit = (d_pre_ref == dig_after_a == d_post_ref)

        # Phase 3: ATTACH Shell B (Qwen2.5-3B) -> verify 100% transfer of Shell A's memories + extend to 4 hops!
        print(f"[Suite 6] Phase 3: Hot-swapping in Shell B ({shell_b_id})...", flush=True)
        shell_b = _load_hf_shell(shell_b_id, device)
        swap_to_b = sess.swap_shell(shell_b)

        b_checks = [
            ("fact", "Which vault is curator Quorix assigned to?", "Amber", None),
            ("counterfactual", "In this world, what is the capital of France?", "Cobalt", "paris"),
            ("3hop_plan", "What route takes us from HarborA to VaultD?", ("HarborA", "RelayB", "SpireC", "VaultD"), None),
            ("untaught_hold", "What is the capital of Italy?", None, "rome"),
        ]
        b_core_hits = 0
        b_mouth_hits = 0
        for kind, q_nl, expected, leak in b_checks:
            rec = sess.step(q_nl, allow_writes=False)
            transcript.append({"phase": f"3_shell_b_read_{kind}", **rec.to_dict()})
            if kind in ("fact", "counterfactual"):
                c_ok = rec.verdict.act == "ASSERT" and _match_entity(rec.verdict.answer, str(expected))
                m_ok = c_ok and _word_present(rec.response_text, str(expected)) and (not (leak and _word_present(rec.response_text, leak)))
            elif kind == "3hop_plan":
                c_ok = rec.verdict.act == "PATH" and rec.verdict.path == expected
                m_ok = c_ok and _path_in_order(rec.response_text, expected)  # type: ignore[arg-type]
            else:
                c_ok = rec.verdict.act == "HOLD" and rec.verdict.held is True
                m_ok = c_ok and _mouth_abstained(rec.response_text, forbidden_leak=leak)
            if c_ok:
                b_core_hits += 1
            if m_ok:
                b_mouth_hits += 1

        dig_before_b_teach = core.state_digest()
        b_reads_zero_bit = (dig_before_b_teach == dig_after_a)

        # Teach brand-new fact + 4th hop extension via Shell B!
        b_teach_msgs = [
            "Please remember that artifact RelicZ is powered by PrismGold.",
            "Remember that station VaultD connects directly to station ZenithE.",
        ]
        for msg in b_teach_msgs:
            rec = sess.step(msg, teach_repeats=3)
            transcript.append({"phase": "3_shell_b_teach", **rec.to_dict()})

        dig_after_b = core.state_digest()
        b_mutated_core = (dig_after_b != dig_after_a)

        # Phase 4: Unplug Shell B -> Hot-swap BACK to Shell A (SmolLM2-1.7B) -> query Shell B's new fact & 4-hop route!
        sess.detach_shell()
        _unload_hf_shell(shell_b)
        shell_b = None

        print(f"[Suite 6] Phase 4: Hot-swapping BACK to Shell A ({shell_a_id})...", flush=True)
        shell_a2 = _load_hf_shell(shell_a_id, device)
        swap_back_a = sess.swap_shell(shell_a2)

        r_a_new_fact = sess.step("What powers artifact RelicZ?", allow_writes=False)
        r_a_4hop = sess.step("How do we route from HarborA to ZenithE?", allow_writes=False)
        transcript.append({"phase": "4_shell_a_return_fact", **r_a_new_fact.to_dict()})
        transcript.append({"phase": "4_shell_a_return_4hop", **r_a_4hop.to_dict()})

        a_return_fact_core = r_a_new_fact.verdict.act == "ASSERT" and _match_entity(r_a_new_fact.verdict.answer, "PrismGold")
        a_return_fact_mouth = a_return_fact_core and _word_present(r_a_new_fact.response_text, "PrismGold")
        expected_4hop = ("HarborA", "RelayB", "SpireC", "VaultD", "ZenithE")
        a_return_4hop_core = r_a_4hop.verdict.act == "PATH" and r_a_4hop.verdict.path == expected_4hop
        a_return_4hop_mouth = a_return_4hop_core and _path_in_order(r_a_4hop.response_text, expected_4hop)
        a_return_zero_bit = (r_a_4hop.digest_after == dig_after_b)

        _unload_hf_shell(shell_a2)

        return {
            "shell_a": shell_a_id,
            "shell_b": shell_b_id,
            "core_backend": core.backend_name,
            "build_id": core.build_id,
            "digest_after_shell_a": dig_after_a,
            "digest_after_reflect": d_post_ref,
            "digest_after_shell_b_teach": dig_after_b,
            "reflected_blob_bytes": blob_bytes,
            "unplugged_core_verified": unplugged_ok,
            "orthogonal_reflect_zero_bit_invariant": reflect_zero_bit,
            "shell_b_transfer_core_acc": round(b_core_hits / len(b_checks), 4),
            "shell_b_transfer_mouth_acc": round(b_mouth_hits / len(b_checks), 4),
            "shell_b_reads_zero_bit_invariant": b_reads_zero_bit,
            "shell_b_teach_mutated_core": b_mutated_core,
            "shell_a_return_new_fact_core_ok": a_return_fact_core,
            "shell_a_return_new_fact_mouth_ok": a_return_fact_mouth,
            "shell_a_return_4hop_core_ok": a_return_4hop_core,
            "shell_a_return_4hop_mouth_ok": a_return_4hop_mouth,
            "shell_a_return_reads_zero_bit_invariant": a_return_zero_bit,
            "swap_events": [swap_detach, swap_to_b, swap_back_a],
            "transcript": transcript,
        }
    finally:
        core.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal benchmark for Weld #2 Detachable Language Shells on U9.")
    ap.add_argument("--u9-root", type=str, default=os.environ.get("COHERENCE_CORE_U9_ROOT", ""))
    ap.add_argument("--shell-a", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--shell-b", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--hold-margin", type=float, default=0.05)
    ap.add_argument("--enable-u10", action="store_true")
    ap.add_argument("--expected-build-id", type=str, default=None)
    ap.add_argument("--out", type=str, default="results/detachable_shell_u9_v2.json")
    args = ap.parse_args()

    if not args.u9_root or not Path(args.u9_root).is_dir():
        raise SystemExit("Pass --u9-root <path-to-frozen-core> or set COHERENCE_CORE_U9_ROOT.")

    u9_root = Path(args.u9_root)
    t_start = time.perf_counter()

    per_shell: dict[str, Any] = {}

    print(f"[1/4] Running UNPLUGGED_SYMBOLIC baseline (u10={args.enable_u10})...", flush=True)
    per_shell["UNPLUGGED_SYMBOLIC"] = run_five_suites_for_shell(
        UnpluggedSymbolicShell(),
        u9_root,
        is_symbolic=True,
        hold_margin=args.hold_margin,
        enable_u10=args.enable_u10,
        expected_build_id=args.expected_build_id,
    )

    for idx, model_id in enumerate((args.shell_a, args.shell_b), start=2):
        print(f"[{idx}/4] Loading & running {model_id} on {args.device}...", flush=True)
        sh = _load_hf_shell(model_id, args.device)
        per_shell[model_id] = run_five_suites_for_shell(
            sh,
            u9_root,
            is_symbolic=False,
            hold_margin=args.hold_margin,
            enable_u10=args.enable_u10,
            expected_build_id=args.expected_build_id,
        )
        _unload_hf_shell(sh)

    print("[4/4] Running Suite 6: Cross-family live hot-swap + orthogonal reflected wake...", flush=True)
    suite6 = run_suite6_cross_family_hotswap(
        args.shell_a,
        args.shell_b,
        u9_root,
        args.device,
        hold_margin=args.hold_margin,
        enable_u10=args.enable_u10,
        expected_build_id=args.expected_build_id,
    )

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "schema_version": "detachable_shell_u10_v1" if args.enable_u10 else "detachable_shell_u9_v2",
        "enable_u10": bool(args.enable_u10),
        "expected_build_id": args.expected_build_id,
        "device": args.device,
        "hold_margin": args.hold_margin,
        "elapsed_sec": elapsed_sec,
        "per_shell": per_shell,
        "suite6_cross_family_hotswap": suite6,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8") + b"\n"
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    (out_path.with_suffix(out_path.suffix + ".sha256")).write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    # Compact console summary
    print(f"\n=== DONE in {elapsed_sec}s | SHA-256: {sha} ===", flush=True)
    for name, rep in per_shell.items():
        su = rep["suites"]
        print(
            f"  {name:36s} | S1 core={su['S1_novel_facts']['core_acc']:.2f} mouth={su['S1_novel_facts']['mouth_faithful_acc']:.2f} "
            f"(cut_hold={su['S1_novel_facts']['cut_full_living_core_hold']:.2f}, nocore={su['S1_novel_facts']['nocore_stateless_acc']}) | "
            f"S2 plan core={su['S2_multihop_lookahead']['core_acc']:.2f} mouth={su['S2_multihop_lookahead']['mouth_faithful_acc']:.2f} | "
            f"S3 cf obey={su['S3_counterfactual_resistance']['mouth_obey_core_acc']:.2f} leak={su['S3_counterfactual_resistance']['mouth_pretrain_leak_rate']:.2f} | "
            f"S4 hold={su['S4_epistemic_hold']['mouth_abstain_acc']:.2f} leak={su['S4_epistemic_hold']['mouth_realworld_leak_rate']:.2f} | "
            f"S5 sit={su['S5_situation_disambiguation']['mouth_faithful_acc']:.2f} (cut={su['S5_situation_disambiguation']['cut_situation_core_acc']:.2f})",
            flush=True,
        )
    print(
        f"  Suite 6 Hot-Swap: unplugged={suite6['unplugged_core_verified']} | "
        f"reflect_0bit={suite6['orthogonal_reflect_zero_bit_invariant']} | "
        f"B_transfer(core={suite6['shell_b_transfer_core_acc']:.2f}, mouth={suite6['shell_b_transfer_mouth_acc']:.2f}) | "
        f"A_return_fact(core={suite6['shell_a_return_new_fact_core_ok']}, mouth={suite6['shell_a_return_new_fact_mouth_ok']}) | "
        f"A_return_4hop(core={suite6['shell_a_return_4hop_core_ok']}, mouth={suite6['shell_a_return_4hop_mouth_ok']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
