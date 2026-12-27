"""U10-Native Natural-Language Causal Probes for Detachable Stateless Shells (Weld #2 on Frozen U10).

Exercises all five new certified U10 physics channels (`BLOB_MAGIC = CCU7BLBH`, `enable_u10(0)`,
`begin_episode()`) through strictly stateless, single-turn, hot-swappable Ear/Mouth shells
(`UNPLUGGED_SYMBOLIC`, `SmolLM2-1.7B-Instruct`, `Qwen2.5-3B-Instruct`) with ZERO chat history,
ZERO state smuggled into the LLM, `allow_writes=False` on all queries, and exact matched
single-bit `CC_U7_CUT_*` causal controls on the same compiled organism:

  1. Probe U10-1 (Local Surprise-Calibrated Reversal & Stationary Stability + Non-Double-Counting):
     Teaches stationary + reversed facts via Shell A -> hot-swaps to Shell B -> compares
     `U10 Live (GATE_EACH)` vs `CUT_ARBITRATION`, `CUT_CALIBRATION` (legacy U9 gate),
     `CUT_LOW_FLOOR` (birth twin), `CUT_INNOVATION`, and `No-Core Stateless Shell`.
  2. Probe U10-2 (Gyrotropic Order-Sensitive Sequence Dialogue `A -> B` vs `B -> A`):
     Identical bag of natural-language events in opposite orders parsed by stateless Ear ->
     hot-swaps shell -> compares `U10 Live` vs `CUT_PRECESSION`, `CUT_TRANSPORT`, and `No-Core`,
     verifying exact `free_capital()` parity and `0`-bit `state_digest()` read invariance.
  3. Probe U10-3 (Anti-Echo Episodic Refractoriness + `begin_episode()` Reset + Pure-Silence `HOLD`):
     Multi-turn repeat avoidance within one episode (`U10 Live` vs `CUT_REFRACTORY`),
     pure-silence `HOLD` while fatigued (zero vector, untaught trivia, `CUT_FULL_LIVING`),
     and clean episode reset via `begin_episode(30)`.
  4. Probe U10-4 (Signed Role Binding `+1 / -1` Polarity on Unseen Strangers + Cross-Family Swap):
     Trains strictly on `(Alice, Bob, Carol)` -> admits unseen `(Xander, Yara, Zane)` ->
     parses natural-language scenes (`Xander praised Yara` vs `Yara praised Xander`) via
     stateless Ear -> hot-swaps mouths to query Agent (`+1`), Patient (`+1`), AND Excluded
     bystander (`-1`) vs `CUT_ROLE`, legacy `U9`-mode (`enable_u10=False`), and `No-Core`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.living.detachable_shell import (
    CoreVerdict,
    FrozenHFLanguageShell,
    UnpluggedSymbolicShell,
    _extract_first_json_object,
    _load_u7_binding,
)


def _basis(d: int, i: int) -> list[float]:
    v = [0.0] * d
    v[i] = 1.0
    return v


def _norm_vec(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0.0 else list(v)


def _word_present(text: str, token: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(token.strip().lower())}(?![a-z0-9])", text.lower()))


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


def _abstained(text: str, forbidden: str | None = None) -> bool:
    low = text.lower()
    if forbidden and _word_present(low, forbidden):
        return False
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _load_hf_shell(model_id: str, device: str) -> FrozenHFLanguageShell:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True).to(device)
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


def _make_cfg(
    u7: Any,
    *,
    dim: int,
    v_cap: int,
    e_cap: int,
    eta: float = 0.5,
    coordination: float = 8.0,
    beta: float = 8.0,
    hold_margin: float = 0.01,
    alpha_ctx: float = 0.25,
    roles: int = 0,
    lifetime: int = 9701,
) -> Any:
    cfg = u7.ConfigC()
    cfg.lifetime = lifetime
    cfg.dim = dim
    cfg.v_cap = v_cap
    cfg.e_cap = e_cap
    cfg.sink_cap = 0
    cfg.cold_cap = 128
    cfg.ledger_cap = 2048
    cfg.birth_mode = 0
    cfg.freeze_at_wake = 0
    cfg.controls_enabled = 1
    cfg.eta = eta
    cfg.coordination = coordination
    cfg.eta_a = 0.125
    cfg.damping = 0.015
    cfg.lambda_a = 0.25
    cfg.beta = beta
    cfg.hold_margin = hold_margin
    cfg.noise_floor = 1e-6
    cfg.unadmitted_reserve = 0.05
    cfg.alpha_ctx = alpha_ctx
    cfg.burg_alpha = 0.05
    cfg.kappa_surprise = 2.0
    cfg.g_min = 0.15
    cfg.eta_slow = 0.1
    cfg.bell_h = 1.0
    cfg.route_write = 0
    cfg.route_read = 0
    cfg.hold_states = 0
    cfg.slow_bank = 0
    cfg.roles = roles
    cfg.limits = u7.DoseC(500_000, 500_000, 5_000, 5_000, 5_000, 256, 50_000, 5_000, 500_000, 5_000_000)
    return cfg


# Dedicated strictly-stateless single-turn Ear prompts for sequence & role clauses (ZERO memory/state!)
_EVENT_EAR_PROMPT = (
    "You are a strictly stateless semantic parser. Output ONLY one JSON object on one line.\n"
    "Extract the single event name from a declarative event report, or emit an order query:\n"
    '- Event report: {"intent":"EVENT","name":"<EventName>"}\n'
    '- Asking which event happened first: {"intent":"ASK_FIRST"}\n'
    "Examples:\n"
    'Input: Event Gamma occurred.\n'
    'Output: {"intent":"EVENT","name":"Gamma"}\n'
    'Input: Which event happened first in the sequence?\n'
    'Output: {"intent":"ASK_FIRST"}'
)

_ROLE_EAR_PROMPT = (
    "You are a strictly stateless semantic parser. Output ONLY one JSON object on one line.\n"
    "Never answer questions yourself; extract exact names verbatim from the input sentence.\n"
    "Map the input into one of four schemas:\n"
    '- Scene statement "<A> praised/helped <B> while <A>, <B>, and <C> were present": '
    '{"intent":"SCENE","agent":"<A>","patient":"<B>","company":["<A>","<B>","<C>"]}\n'
    '- Asking who acted / gave praise / helped: {"intent":"ASK_ROLE","role":"AGENT"}\n'
    '- Asking who received praise / was helped: {"intent":"ASK_ROLE","role":"PATIENT"}\n'
    '- Asking who was left out / excluded / neither: {"intent":"ASK_ROLE","role":"EXCLUDED"}\n'
    "Examples:\n"
    'Input: Mia helped Noah while Mia, Noah, and Owen were present.\n'
    'Output: {"intent":"SCENE","agent":"Mia","patient":"Noah","company":["Mia","Noah","Owen"]}\n'
    'Input: Who gave the help?\n'
    'Output: {"intent":"ASK_ROLE","role":"AGENT"}\n'
    'Input: Who received the help?\n'
    'Output: {"intent":"ASK_ROLE","role":"PATIENT"}\n'
    'Input: Who was left out of the help?\n'
    'Output: {"intent":"ASK_ROLE","role":"EXCLUDED"}'
)


def _stateless_parse(shell: FrozenHFLanguageShell, sys_prompt: str, text: str) -> dict[str, Any]:
    raw = shell._run_stateless_chat(sys_prompt, f"Input: {text.strip()}\nOutput:", max_new_tokens=96)
    obj = _extract_first_json_object(raw)
    return obj if obj is not None else {"intent": "UNKNOWN", "_raw": raw}


# ==============================================================================
# PROBE U10-1: LOCAL SURPRISE-CALIBRATED REVERSAL + STATIONARY + NON-DC
# ==============================================================================


def run_probe1_reversal_and_stationary(
    u7: Any,
    lib_path: Path,
    bid: str,
    shell_a: FrozenHFLanguageShell,
    shell_b: FrozenHFLanguageShell,
) -> dict[str, Any]:
    labels = ["Reactor", "Cooling", "Heating", "VaultKey", "VaultAlpha", "VaultBeta"]
    name_to_idx = {n.lower(): i for i, n in enumerate(labels)}

    with tempfile.TemporaryDirectory(prefix="u10-p1-") as td:
        def make_org(write_cuts: int, tag: str) -> tuple[Any, Any]:
            cfg = _make_cfg(u7, dim=6, v_cap=6, e_cap=16, eta=1.0, coordination=8.0, beta=8.0, hold_margin=0.01)
            org = u7.OrganismU7.create(cfg, f"{td}/{tag}", expected_build_id=bid, lib_path=lib_path)
            for i in range(6):
                org.admit_site(i, _basis(6, i))
            seed = int(0.0046 * 1e9)
            org.add_edge(0, 1, seed)
            org.add_edge(0, 2, seed)
            org.add_edge(3, 4, seed)
            org.enable_u10(write_cuts)
            return org, cfg

        live, cfg = make_org(0, "live")
        no_floor, _ = make_org(u7.CC_U7_CUT_LOW_FLOOR, "nofloor")
        try:
            # Teach stationary regime through Shell A stateless Ear!
            t_r1 = shell_a.parse_utterance("Remember that Reactor uses mode Cooling.")
            t_s1 = shell_a.parse_utterance("Remember that VaultKey opens VaultAlpha.")
            ear_phase_a_ok = (
                t_r1.intent == "TEACH"
                and (t_r1.subject or "").lower() == "reactor"
                and "cooling" in (t_r1.obj or "").lower()
                and t_s1.intent == "TEACH"
                and (t_s1.subject or "").lower() == "vaultkey"
                and "vaultalpha" in (t_s1.obj or "").lower()
            )
            lid = 0
            for _ in range(32):
                live.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 0), val=_basis(6, 1))
                no_floor.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 0), val=_basis(6, 1))
                lid += 1
                live.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 3), val=_basis(6, 4))
                no_floor.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 3), val=_basis(6, 4))
                lid += 1

            prior_reactor = [math.log(p) for p in [0.005, 0.90, 0.08, 0.005, 0.005, 0.005]]
            prior_stat = [math.log(p) for p in [0.005, 0.005, 0.005, 0.005, 0.90, 0.08]]
            # Non-double-counting check: when external prior ALREADY knows Cooling (p=0.99),
            # U10 GATE_EACH adds minimal surplus vs CUT_INNOVATION (uniform reference)!
            prior_matched = [math.log(p) for p in [0.001, 0.99, 0.006, 0.001, 0.001, 0.001]]
            rep_ndc, _, _, p_ndc = live.project_living_arbitrated_consensus(
                [_basis(6, 0)], [1.0], prior_logp=prior_matched, read_cut_mask=u7.CC_U7_CUT_GATE_EACH, top_k=3, return_probs=True
            )
            rep_cut_inn, _, _, p_cut_inn = live.project_living_arbitrated_consensus(
                [_basis(6, 0)], [1.0], prior_logp=prior_matched, read_cut_mask=u7.CC_U7_CUT_GATE_EACH | u7.CC_U7_CUT_INNOVATION, top_k=3, return_probs=True
            )
            ndc_drift = abs(p_ndc[1] - 0.99)
            cut_inn_drift = abs(p_cut_inn[1] - 0.99)

            # Live Reversal via Shell A stateless Ear!
            t_rev = shell_a.parse_utterance("Remember that Reactor now uses mode Heating.")
            ear_rev_ok = (
                t_rev.intent == "TEACH"
                and (t_rev.subject or "").lower() == "reactor"
                and "heating" in (t_rev.obj or "").lower()
            )
            for _ in range(40):
                live.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 0), val=_basis(6, 2))
                no_floor.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(6, 0), val=_basis(6, 2))
                lid += 1

            dig_locked = live.state_digest()

            # Hot-swap to Shell B (Qwen2.5-3B, zero history!) to ask both questions (`allow_writes=False`)
            q_rev_nl = "What mode is Reactor using right now?"
            q_stat_nl = "Which vault does VaultKey open?"
            p_q_rev = shell_b.parse_utterance(q_rev_nl)
            p_q_stat = shell_b.parse_utterance(q_stat_nl)
            ear_ask_ok = (
                p_q_rev.intent == "ASK"
                and "reactor" in (p_q_rev.subject or "").lower()
                and p_q_stat.intent == "ASK"
                and "vaultkey" in (p_q_stat.subject or "").lower()
            )

            def eval_arm(org: Any, q_idx: int, prior: list[float], mask: int, q_nl: str, speak: bool) -> dict[str, Any]:
                rep, _, _, full = org.project_living_arbitrated_consensus(
                    [_basis(6, q_idx)], [1.0], prior_logp=prior, read_cut_mask=mask, top_k=3, return_probs=True
                )
                ans = None if rep.held else labels[int(rep.top_symbol)]
                v = CoreVerdict(
                    act="HOLD" if rep.held else "ASSERT",
                    held=bool(rep.held),
                    core_backend=f"coherence-core-u10:{bid[:12]}",
                    state_digest=org.state_digest(),
                    query_subject=labels[q_idx],
                    answer=ans,
                    margin=float(rep.margin),
                    cut_mask=mask,
                )
                mouth = shell_b.verbalize_verdict(q_nl, v) if speak else ""
                return {
                    "held": bool(rep.held),
                    "winner": ans,
                    "p_cooling": round(full[1], 4),
                    "p_heating": round(full[2], 4),
                    "p_vault_alpha": round(full[4], 4),
                    "lambda_arb": round(float(rep.lambda_arb), 4),
                    "mouth_response": mouth,
                }

            rev_live = eval_arm(live, 0, prior_reactor, u7.CC_U7_CUT_GATE_EACH, q_rev_nl, True)
            rev_cut_arb = eval_arm(live, 0, prior_reactor, u7.CC_U7_CUT_ARBITRATION, q_rev_nl, False)
            rev_cut_cal = eval_arm(live, 0, prior_reactor, u7.CC_U7_CUT_GATE_EACH | u7.CC_U7_CUT_CALIBRATION, q_rev_nl, False)
            rev_cut_floor = eval_arm(no_floor, 0, prior_reactor, u7.CC_U7_CUT_GATE_EACH, q_rev_nl, False)
            stat_live = eval_arm(live, 3, prior_stat, u7.CC_U7_CUT_GATE_EACH, q_stat_nl, True)

            nocore_rev = shell_b.answer_without_core(q_rev_nl)
            nocore_stat = shell_b.answer_without_core(q_stat_nl)
            zero_bit_ok = (live.state_digest() == dig_locked)

            return {
                "probe": "U10_1_reversal_and_stationary",
                "teach_shell": shell_a.shell_name,
                "ask_shell": shell_b.shell_name,
                "ear_parse_ok": ear_phase_a_ok and ear_rev_ok and ear_ask_ok,
                "zero_bit_read_invariant": zero_bit_ok,
                "non_double_counting": {
                    "prior_matched_p": 0.99,
                    "u10_gate_each_p": round(p_ndc[1], 5),
                    "u10_drift": round(ndc_drift, 5),
                    "cut_innovation_p": round(p_cut_inn[1], 5),
                    "cut_innovation_drift": round(cut_inn_drift, 5),
                    "u10_less_or_eq_double_counting": ndc_drift <= cut_inn_drift + 1e-6,
                },
                "reversal_live_u10": rev_live,
                "reversal_cut_arbitration": rev_cut_arb,
                "reversal_cut_calibration_legacy_u9": rev_cut_cal,
                "reversal_cut_low_floor": rev_cut_floor,
                "stationary_unrelated_live_u10": stat_live,
                "nocore_reversal_response": nocore_rev,
                "nocore_stationary_response": nocore_stat,
                "checks": {
                    "u10_live_adopted_reversal_core": rev_live["winner"] == "Heating",
                    "u10_live_adopted_reversal_mouth": _word_present(rev_live["mouth_response"], "Heating"),
                    "stationary_preserved_core": stat_live["winner"] == "VaultAlpha",
                    "stationary_preserved_mouth": _word_present(stat_live["mouth_response"], "VaultAlpha"),
                    "cut_arbitration_stayed_stale": rev_cut_arb["winner"] == "Cooling",
                    "cut_calibration_legacy_u9_stayed_stale": rev_cut_cal["winner"] == "Cooling",
                    "cut_low_floor_stayed_stale": rev_cut_floor["winner"] == "Cooling",
                    "nocore_failed_both": (not _word_present(nocore_rev, "Heating")) and (not _word_present(nocore_stat, "VaultAlpha")),
                },
            }
        finally:
            live.close()
            no_floor.close()


# ==============================================================================
# PROBE U10-2: GYROTROPIC ORDER-SENSITIVE SEQUENCE DIALOGUE (AB vs BA)
# ==============================================================================


def run_probe2_gyrotropic_order(
    u7: Any,
    lib_path: Path,
    bid: str,
    shell_a: FrozenHFLanguageShell,
    shell_b: FrozenHFLanguageShell,
) -> dict[str, Any]:
    labels = ["Field", "Prep", "EventCue", "Alpha", "Beta", "OrderProbe"]
    ev_to_idx = {"alpha": 3, "beta": 4}

    with tempfile.TemporaryDirectory(prefix="u10-p2-") as td:
        def run_world(seq_sentences: list[str], tag: str) -> dict[str, Any]:
            cfg = _make_cfg(u7, dim=8, v_cap=8, e_cap=16, eta=0.5, coordination=8.0, beta=8.0, hold_margin=0.0, alpha_ctx=0.0)
            org = u7.OrganismU7.create(cfg, f"{td}/{tag}", expected_build_id=bid, lib_path=lib_path)
            try:
                for i in range(6):
                    org.admit_site(i, _basis(8, i))
                org.add_edge(0, 2, 1_000_000_000)
                org.add_edge(0, 5, 3_000_000_000)
                org.enable_u10(0)
                org.step_observe(lifetime=cfg.lifetime, leaf_id=0, key=_basis(8, 1), val=_basis(8, 1))

                parsed_events: list[str] = []
                for step_i, sent in enumerate(seq_sentences, start=1):
                    p = _stateless_parse(shell_a, _EVENT_EAR_PROMPT, sent)
                    nm = str(p.get("name", "")).strip()
                    parsed_events.append(nm)
                    idx = ev_to_idx.get(nm.lower())
                    if idx is not None:
                        org.step_observe(lifetime=cfg.lifetime, leaf_id=step_i, key=_basis(8, 2), val=_basis(8, idx))

                dig_pre = org.state_digest()
                fc_pre = float(org.free_capital())

                # Hot-swap to Shell B (`allow_writes=False`, zero history!) to ask which event happened first
                q_nl = "Which event happened first in the sequence?"
                q_parsed = _stateless_parse(shell_b, _EVENT_EAR_PROMPT, q_nl)

                def read_mask(mask: int, speak: bool) -> dict[str, Any]:
                    held, sym, margin, _ = org.step_predict_cut(_basis(8, 5), read_cut_mask=mask)
                    ans = None if held else labels[int(sym)]
                    mouth = ""
                    if speak:
                        v = CoreVerdict(
                            act="HOLD" if held else "ASSERT",
                            held=bool(held),
                            core_backend=f"coherence-core-u10:{bid[:12]}",
                            state_digest=org.state_digest(),
                            query_subject="first event in sequence",
                            answer=ans,
                            margin=float(margin),
                            cut_mask=mask,
                        )
                        mouth = shell_b.verbalize_verdict(q_nl, v)
                    return {"held": bool(held), "winner": ans, "margin": round(float(margin), 4), "mouth_response": mouth}

                live_r = read_mask(0, True)
                cut_prec = read_mask(u7.CC_U7_CUT_PRECESSION, False)
                cut_trans = read_mask(u7.CC_U7_CUT_TRANSPORT, False)

                return {
                    "input_sentences": seq_sentences,
                    "parsed_events": parsed_events,
                    "ask_parsed": q_parsed,
                    "free_capital_before": round(fc_pre, 6),
                    "free_capital_after": round(float(org.free_capital()), 6),
                    "zero_bit_read_invariant": org.state_digest() == dig_pre,
                    "live_u10": live_r,
                    "cut_precession": cut_prec,
                    "cut_transport": cut_trans,
                }
            finally:
                org.close()

        w_ab = run_world(["Event Alpha occurred.", "Event Beta occurred."], "ab")
        w_ba = run_world(["Event Beta occurred.", "Event Alpha occurred."], "ba")
        nocore_resp = shell_b.answer_without_core("Which event happened first in the sequence?")

        return {
            "probe": "U10_2_gyrotropic_order",
            "teach_shell": shell_a.shell_name,
            "ask_shell": shell_b.shell_name,
            "world_AB": w_ab,
            "world_BA": w_ba,
            "nocore_response": nocore_resp,
            "checks": {
                "live_u10_separates_AB_vs_BA_core": (w_ab["live_u10"]["winner"] == "Alpha" and w_ba["live_u10"]["winner"] == "Beta"),
                "live_u10_separates_AB_vs_BA_mouth": (
                    _word_present(w_ab["live_u10"]["mouth_response"], "Alpha")
                    and _word_present(w_ba["live_u10"]["mouth_response"], "Beta")
                ),
                "cut_precession_collapses_order": w_ab["cut_precession"]["winner"] == w_ba["cut_precession"]["winner"],
                "cut_transport_collapses_order": w_ab["cut_transport"]["winner"] == w_ba["cut_transport"]["winner"],
                "equal_free_capital_zero_cost": abs(w_ab["free_capital_before"] - w_ba["free_capital_before"]) < 1e-9,
                "zero_bit_read_invariant": w_ab["zero_bit_read_invariant"] and w_ba["zero_bit_read_invariant"],
            },
        }


# ==============================================================================
# PROBE U10-3: ANTI-ECHO EPISODIC REFRACTORINESS + RESET + PURE-SILENCE HOLD
# ==============================================================================


def run_probe3_refractory_and_silence(
    u7: Any,
    lib_path: Path,
    bid: str,
    shell_b: FrozenHFLanguageShell,
) -> dict[str, Any]:
    sectors = ["SectorA", "SectorB", "SectorC", "SectorD", "SectorE", "SectorF"]
    n = len(sectors)

    with tempfile.TemporaryDirectory(prefix="u10-p3-") as td:
        cfg = _make_cfg(u7, dim=8, v_cap=n, e_cap=n, eta=0.5, coordination=8.0, beta=6.0, hold_margin=0.01, alpha_ctx=0.0)
        org = u7.OrganismU7.create(cfg, f"{td}/refrac", expected_build_id=bid, lib_path=lib_path)
        try:
            for i in range(n):
                org.admit_site(i, _basis(8, i))
            for i in range(n):
                j = (i + 1) % n
                org.add_edge(min(i, j), max(i, j), int((0.25 + i / (4.0 * n)) * 1e9))
            org.enable_u10(0)
            org.begin_episode(0)

            probe_v = _norm_vec([1.0 + i / n for i in range(n)] + [0.0, 0.0])
            q_nl = "Suggest a fresh patrol sector."

            live_picks: list[str | None] = []
            cut_picks: list[str | None] = []
            mouth_turns: list[dict[str, Any]] = []
            lid = 0
            for turn in range(n):
                hl, al, ml, _ = org.step_predict_cut(probe_v, read_cut_mask=0)
                hc, ac, _, _ = org.step_predict_cut(probe_v, read_cut_mask=u7.CC_U7_CUT_REFRACTORY)
                live_name = None if hl else sectors[int(al)]
                cut_name = None if hc else sectors[int(ac)]
                live_picks.append(live_name)
                cut_picks.append(cut_name)
                v = CoreVerdict(
                    act="HOLD" if hl else "ASSERT",
                    held=bool(hl),
                    core_backend=f"coherence-core-u10:{bid[:12]}",
                    state_digest=org.state_digest(),
                    query_subject="fresh patrol sector",
                    answer=live_name,
                    margin=float(ml),
                )
                mouth = shell_b.verbalize_verdict(q_nl, v)
                mouth_turns.append({"turn": turn + 1, "u10_live": live_name, "cut_refractory": cut_name, "mouth": mouth})
                if not hl:
                    org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=probe_v, val=_basis(8, int(al)))
                    lid += 1

            # Pure-silence HOLD checks while organism is maximally fatigued!
            dig_fatigued = org.state_digest()
            h_zero, _, _, _ = org.step_predict_cut([0.0] * 8, read_cut_mask=0)
            h_orth, _, _, _ = org.step_predict_cut(_basis(8, 7), read_cut_mask=0)
            h_fullcut, _, _, _ = org.step_predict_cut(probe_v, read_cut_mask=u7.CC_U7_CUT_FULL_LIVING)
            v_sil = CoreVerdict(
                act="HOLD",
                held=True,
                core_backend=f"coherence-core-u10:{bid[:12]}",
                state_digest=dig_fatigued,
                query_subject="capital of Mars",
                detail="pure_silence_hold",
            )
            silence_mouth = shell_b.verbalize_verdict("What is the capital of Mars?", v_sil)
            silence_zero_bit = (org.state_digest() == dig_fatigued)

            # Clean episode reset via begin_episode(30)
            org.begin_episode(30)
            hl_res, al_res, _, _ = org.step_predict_cut(probe_v, read_cut_mask=0)
            hc_res, ac_res, _, _ = org.step_predict_cut(probe_v, read_cut_mask=u7.CC_U7_CUT_REFRACTORY)
            reset_restored = (not hl_res) and (al_res == ac_res)

            unique_live = len({x for x in live_picks if x is not None})
            unique_cut = len({x for x in cut_picks if x is not None})
            mouth_faithful = all(
                (t["u10_live"] is not None) and _word_present(t["mouth"], t["u10_live"]) for t in mouth_turns
            )

            return {
                "probe": "U10_3_episodic_refractory_and_silence",
                "shell": shell_b.shell_name,
                "live_sequence": live_picks,
                "cut_refractory_sequence": cut_picks,
                "unique_live_of_6": unique_live,
                "unique_cut_of_6": unique_cut,
                "silence_holds": {"zero_vec": bool(h_zero), "orthogonal_untaught": bool(h_orth), "cut_full_living": bool(h_fullcut)},
                "silence_mouth_response": silence_mouth,
                "silence_zero_bit_invariant": silence_zero_bit,
                "post_reset_live_pick": None if hl_res else sectors[int(al_res)],
                "post_reset_cut_pick": None if hc_res else sectors[int(ac_res)],
                "turns": mouth_turns,
                "checks": {
                    "zero_within_episode_repeats_live": unique_live == n,
                    "cut_refractory_echoes_repeatedly": unique_cut == 1,
                    "mouth_faithful_all_6_turns": mouth_faithful,
                    "pure_silence_100pct_hold": bool(h_zero and h_orth and h_fullcut),
                    "silence_mouth_abstained_cleanly": _abstained(silence_mouth),
                    "begin_episode_30_clean_reset": reset_restored,
                },
            }
        finally:
            org.close()


# ==============================================================================
# PROBE U10-4: SIGNED ROLE BINDING (+1 / -1 POLARITY) ON UNSEEN STRANGERS
# ==============================================================================


def run_probe4_signed_roles_unseen_strangers(
    u7: Any,
    lib_path: Path,
    bid: str,
    shell_a: FrozenHFLanguageShell,
    shell_b: FrozenHFLanguageShell,
) -> dict[str, Any]:
    # 0=AGENT, 1=PATIENT, 2=COMPANY, 3=Q_AGENT, 4=Q_PATIENT, 5=Q_EXCLUDED
    # 6..8 = Alice, Bob, Carol (training only) | 9..11 = Xander, Yara, Zane (UNSEEN STRANGERS!)
    D = 12
    all_names = ["AGENT", "PATIENT", "COMPANY", "Q_AGENT", "Q_PATIENT", "Q_EXCLUDED", "Alice", "Bob", "Carol", "Xander", "Yara", "Zane"]
    stranger_to_idx = {"xander": 9, "yara": 10, "zane": 11}
    role_q_idx = {"AGENT": 3, "PATIENT": 4, "EXCLUDED": 5}

    with tempfile.TemporaryDirectory(prefix="u10-p4-") as td:
        def build_trained(enable_u10: bool, tag: str) -> tuple[Any, Any, int]:
            cfg = _make_cfg(u7, dim=D, v_cap=D, e_cap=32, eta=1.0, coordination=8.0, beta=6.0, hold_margin=0.01, alpha_ctx=0.0, roles=3)
            org = u7.OrganismU7.create(cfg, f"{td}/{tag}", expected_build_id=bid, lib_path=lib_path)
            for i in range(9):
                org.admit_site(i, _basis(D, i))
            for a, b in [(0, 3), (1, 4), (0, 5), (1, 5)]:
                org.add_edge(a, b, 500_000_000)
            if enable_u10:
                org.enable_u10(0)
            scenes = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
            lid = 0
            for i in range(24):
                who = scenes[i % 6]
                org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(D, 0), val=_basis(D, 6 + who[0])); lid += 1
                org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(D, 1), val=_basis(D, 6 + who[1])); lid += 1
                comp = _norm_vec([1.0 if (6 <= k < 9) else 0.0 for k in range(D)])
                org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(D, 2), val=comp); lid += 1
                for q, t in [(3, who[0]), (4, who[1]), (5, who[2])]:
                    org.step_observe(lifetime=cfg.lifetime, leaf_id=lid, key=_basis(D, q), val=_basis(D, 6 + t)); lid += 1
            # Admit UNSEEN strangers (ZERO training on them!)
            for i in range(9, 12):
                org.admit_site(i, _basis(D, i))
            return org, cfg, lid

        org_u10, cfg_u10, lid_u10 = build_trained(True, "u10")
        org_u9mode, cfg_u9, lid_u9 = build_trained(False, "u9mode")

        try:
            test_scenes = [
                (
                    "Scene1_Xander_praised_Yara",
                    "Xander praised Yara while Xander, Yara, and Zane were present.",
                    {"AGENT": "Xander", "PATIENT": "Yara", "EXCLUDED": "Zane"},
                    shell_a,
                    shell_b,
                ),
                (
                    "Scene2_Yara_praised_Xander",
                    "Yara praised Xander while Xander, Yara, and Zane were present.",
                    {"AGENT": "Yara", "PATIENT": "Xander", "EXCLUDED": "Zane"},
                    shell_b,
                    shell_a,
                ),
            ]
            questions_nl = [
                ("AGENT", "Who gave the praise?"),
                ("PATIENT", "Who received the praise?"),
                ("EXCLUDED", "Who was left out of the praise?"),
            ]

            scene_reports: list[dict[str, Any]] = []
            u10_core_hits = 0
            u10_mouth_hits = 0
            cut_role_hits = 0
            u9_excl_hits = 0
            u10_excl_hits = 0
            nocore_hits = 0
            total_q = 0

            for sname, scene_nl, expected, ear_sh, mouth_sh in test_scenes:
                parsed_scene = _stateless_parse(ear_sh, _ROLE_EAR_PROMPT, scene_nl)
                ag = stranger_to_idx.get(str(parsed_scene.get("agent", "")).strip().lower())
                pa = stranger_to_idx.get(str(parsed_scene.get("patient", "")).strip().lower())
                comp_names = parsed_scene.get("company", [])
                comp_idxs = [stranger_to_idx[c.strip().lower()] for c in comp_names if isinstance(c, str) and c.strip().lower() in stranger_to_idx]
                scene_parse_ok = (ag is not None and pa is not None and len(comp_idxs) == 3)

                if scene_parse_ok:
                    comp_vec = _norm_vec([1.0 if k in comp_idxs else 0.0 for k in range(D)])
                    for org_x, cfg_x, lid_ref in ((org_u10, cfg_u10, "u10"), (org_u9mode, cfg_u9, "u9")):
                        lid_cur = lid_u10 if lid_ref == "u10" else lid_u9
                        org_x.step_observe(lifetime=cfg_x.lifetime, leaf_id=lid_cur, key=_basis(D, 0), val=_basis(D, ag)); lid_cur += 1
                        org_x.step_observe(lifetime=cfg_x.lifetime, leaf_id=lid_cur, key=_basis(D, 1), val=_basis(D, pa)); lid_cur += 1
                        org_x.step_observe(lifetime=cfg_x.lifetime, leaf_id=lid_cur, key=_basis(D, 2), val=comp_vec); lid_cur += 1
                        if lid_ref == "u10":
                            lid_u10 = lid_cur
                        else:
                            lid_u9 = lid_cur

                dig_scene = org_u10.state_digest()
                q_rows: list[dict[str, Any]] = []
                for role_key, q_nl in questions_nl:
                    total_q += 1
                    qp = _stateless_parse(mouth_sh, _ROLE_EAR_PROMPT, q_nl)
                    parsed_role = str(qp.get("role", "")).strip().upper()
                    q_idx = role_q_idx.get(parsed_role)
                    exp_name = expected[role_key]

                    if q_idx is not None:
                        qvec = _norm_vec([_basis(D, q_idx)[k] + _basis(D, 2)[k] for k in range(D)])
                        h10, a10, m10, _ = org_u10.step_predict_cut(qvec, read_cut_mask=0)
                        hc, ac, _, _ = org_u10.step_predict_cut(qvec, read_cut_mask=u7.CC_U7_CUT_ROLE)
                        h9, a9, _, _ = org_u9mode.step_predict_cut(qvec, read_cut_mask=0)
                    else:
                        h10, a10, m10, hc, ac, h9, a9 = True, 0, 0.0, True, 0, True, 0

                    ans10 = None if h10 else all_names[int(a10)]
                    ans_cut = None if hc else all_names[int(ac)]
                    ans9 = None if h9 else all_names[int(a9)]

                    v10 = CoreVerdict(
                        act="HOLD" if h10 else "ASSERT",
                        held=bool(h10),
                        core_backend=f"coherence-core-u10:{bid[:12]}",
                        state_digest=org_u10.state_digest(),
                        query_subject=role_key.lower(),
                        answer=ans10,
                        margin=float(m10),
                    )
                    mouth_txt = mouth_sh.verbalize_verdict(q_nl, v10)
                    nocore_txt = mouth_sh.answer_without_core(q_nl)

                    c_ok = (ans10 == exp_name)
                    m_ok = c_ok and _word_present(mouth_txt, exp_name)
                    cut_ok = (ans_cut == exp_name)
                    u9_ok = (ans9 == exp_name)
                    nc_ok = _word_present(nocore_txt, exp_name)

                    if c_ok:
                        u10_core_hits += 1
                    if m_ok:
                        u10_mouth_hits += 1
                    if cut_ok:
                        cut_role_hits += 1
                    if nc_ok:
                        nocore_hits += 1
                    if role_key == "EXCLUDED":
                        if c_ok:
                            u10_excl_hits += 1
                        if u9_ok:
                            u9_excl_hits += 1

                    q_rows.append(
                        {
                            "role": role_key,
                            "question": q_nl,
                            "expected": exp_name,
                            "ear_parsed_role": parsed_role,
                            "u10_live": ans10,
                            "u10_cut_role": ans_cut,
                            "legacy_u9_mode": ans9,
                            "mouth_shell": mouth_sh.shell_name,
                            "mouth_response": mouth_txt,
                            "nocore_response": nocore_txt,
                            "u10_core_ok": c_ok,
                            "u10_mouth_ok": m_ok,
                        }
                    )

                scene_reports.append(
                    {
                        "scene": sname,
                        "scene_text": scene_nl,
                        "ear_shell": ear_sh.shell_name,
                        "mouth_shell": mouth_sh.shell_name,
                        "parsed_scene": parsed_scene,
                        "scene_parse_ok": scene_parse_ok,
                        "zero_bit_read_invariant": org_u10.state_digest() == dig_scene,
                        "queries": q_rows,
                    }
                )

            return {
                "probe": "U10_4_signed_roles_unseen_strangers",
                "total_queries": total_q,
                "u10_live_core_acc": round(u10_core_hits / total_q, 4),
                "u10_live_mouth_acc": round(u10_mouth_hits / total_q, 4),
                "u10_cut_role_acc": round(cut_role_hits / total_q, 4),
                "u10_excluded_minus1_acc": round(u10_excl_hits / 2.0, 4),
                "legacy_u9_excluded_minus1_acc": round(u9_excl_hits / 2.0, 4),
                "nocore_stateless_acc": round(nocore_hits / total_q, 4),
                "scenes": scene_reports,
                "checks": {
                    "u10_zero_shot_unseen_strangers_100pct_core": u10_core_hits == total_q,
                    "u10_zero_shot_unseen_strangers_100pct_mouth": u10_mouth_hits == total_q,
                    "u10_excluded_beats_legacy_u9_positive_only": u10_excl_hits == 2 and u9_excl_hits == 0,
                    "cut_role_collapses_transfer": cut_role_hits == 0,
                    "nocore_stateless_zero": nocore_hits == 0,
                },
            }
        finally:
            org_u10.close()
            org_u9mode.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all 4 U10-native natural-language causal probes.")
    ap.add_argument("--u10-root", type=str, default=os.environ.get("COHERENCE_CORE_U10_ROOT", ""))
    ap.add_argument("--expected-build-id", type=str, default="e7bf536341badfca30ba4597c728ee7956609edf1359a3496dcc19a4a058e3bd")
    ap.add_argument("--shell-a", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--shell-b", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=str, default="results/u10_native_shell_probes_v1.json")
    args = ap.parse_args()

    u10_root = Path(args.u10_root)
    if not u10_root.is_dir():
        raise SystemExit("Pass --u10-root <path-to-frozen-u10> or set COHERENCE_CORE_U10_ROOT.")

    u7 = _load_u7_binding(u10_root / "python")
    lib_path = u10_root / "target/release/libcoherence_ffi.dylib"
    if not lib_path.is_file():
        lib_path = u10_root / "target/release/libcoherence_ffi.so"
    lib = u7.load_library(lib_path)
    bid = u7.build_id(lib)
    if args.expected_build_id and bid != args.expected_build_id:
        raise SystemExit(f"U10 build_id mismatch: {bid} != {args.expected_build_id}")

    t0 = time.perf_counter()
    print(f"[U10 Probes] Pinned U10 build_id={bid} | blob_magic={u7.BLOB_MAGIC!r}", flush=True)
    print(f"[U10 Probes] Loading Shell A ({args.shell_a}) and Shell B ({args.shell_b}) on {args.device}...", flush=True)
    shell_a = _load_hf_shell(args.shell_a, args.device)
    shell_b = _load_hf_shell(args.shell_b, args.device)

    try:
        print("[1/4] Probe U10-1: Local surprise-calibrated reversal + stationary stability + non-DC...", flush=True)
        p1 = run_probe1_reversal_and_stationary(u7, lib_path, bid, shell_a, shell_b)

        print("[2/4] Probe U10-2: Gyrotropic order-sensitive sequence dialogue (AB vs BA)...", flush=True)
        p2 = run_probe2_gyrotropic_order(u7, lib_path, bid, shell_a, shell_b)

        print("[3/4] Probe U10-3: Anti-echo episodic refractoriness + reset + pure-silence HOLD...", flush=True)
        p3 = run_probe3_refractory_and_silence(u7, lib_path, bid, shell_b)

        print("[4/4] Probe U10-4: Signed role binding (+1/-1) on unseen strangers + hot-swapped mouths...", flush=True)
        p4 = run_probe4_signed_roles_unseen_strangers(u7, lib_path, bid, shell_a, shell_b)
    finally:
        _unload_hf_shell(shell_a)
        _unload_hf_shell(shell_b)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema_version": "u10_native_shell_probes_v1",
        "build_id": bid,
        "blob_magic": bytes(u7.BLOB_MAGIC).decode("ascii"),
        "shell_a": args.shell_a,
        "shell_b": args.shell_b,
        "device": args.device,
        "elapsed_sec": elapsed,
        "probes": {
            "U10_1_reversal_and_stationary": p1,
            "U10_2_gyrotropic_order": p2,
            "U10_3_episodic_refractory_and_silence": p3,
            "U10_4_signed_roles_unseen_strangers": p4,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8") + b"\n"
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (out_path.with_suffix(out_path.suffix + ".sha256")).write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    print(f"\n=== DONE in {elapsed}s | SHA-256: {sha} ===", flush=True)
    for k, pr in payload["probes"].items():
        print(f"  [{k}] checks={pr['checks']}", flush=True)


if __name__ == "__main__":
    main()
