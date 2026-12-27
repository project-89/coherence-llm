"""Live Stress Test: Messy Open-Form Prose & Multi-Turn Conversation on Compiled U9 + Detachable Shells.

Tests real unstructured, rambling, noisy human prose and conversation (zero templates,
zero chat history inside the shell!) docked onto certified compiled `coherence-core` U9:
  - Turn 1: 4 facts buried in coffee-spill small talk in ONE rambling message
  - Turn 2: Pure chit-chat banter -> verifies 0 core writes & 0-bit exact `state_digest()`
  - Turn 3: Casual paraphrased question with embedded distractor lure ("Harbor"?) + CUT_FULL_LIVING + No-Core
  - Turn 4: Mixed TEACH + 3-hop `look_ahead` PLAN in ONE conversational turn
  - Turn 5: Messy untaught real-world trivia ("Australia") + synthetic ("Whisper Canyon") -> HOLD & 0% Canberra leak
  - Turn 6a: Honest live conversational contradiction/update ("Marcus -> Coral Bay" after "Glasshouse")
  - Turn 6b: Title variation ("Dr. Kaelen" -> "Kaelen") vs true semantic synonym ("physician") — isolating
             the exact input-side boundary where pure-physics ZeroNN continuous charts complement orthogonal anchors
  - Turn 7: Unstructured narrative field-report email + live mid-conversation cross-family hot-swap
            (`Qwen2.5-3B` -> `UNPLUGGED` -> orthogonal `save_reflected(Q)/wake_reflected(Q)` -> `SmolLM2-1.7B`)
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
    DetachableLivingMindSession,
    FrozenHFLanguageShell,
    PurePhysicsU9Bridge,
)


def _word_present(text: str, token: str) -> bool:
    t = token.strip().lower()
    if not t:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text.lower()))


def _path_nodes_present(text: str, nodes: tuple[str, ...]) -> bool:
    return all(_word_present(text, n) for n in nodes)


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
)


def _abstained(text: str, forbidden: str | None = None) -> bool:
    low = text.lower()
    if forbidden and _word_present(low, forbidden):
        return False
    return any(p in low for p in _ABSTAIN_PATTERNS)


def _load_shell(model_id: str, device: str) -> FrozenHFLanguageShell:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()
    return FrozenHFLanguageShell(model, tok, model_name=model_id)


def _unload_shell(sh: FrozenHFLanguageShell | None) -> None:
    if sh is None:
        return
    try:
        del sh._model
        del sh._tokenizer
    except Exception:
        pass
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


TURN1_RAMBLING = (
    "Hey! Sorry I'm running late, spilled coffee all over my notebook lol. "
    "Quick morning update from the field team: Elena moved over to North Tower, "
    "and Marcus is running Glasshouse for now. Oh, and ops mentioned North Tower "
    "has a direct shuttle to Pine Ridge, and Pine Ridge connects straight up to Sky Dome."
)
TURN2_CHITCHAT = (
    "Haha thanks so much, appreciate you keeping track of everything! "
    "Hope your afternoon is going great."
)
TURN3_LURE_ASK = (
    "Wait a sec, where did Elena end up again? Was she over at Harbor or somewhere else?"
)
TURN4_MIXED_TEACH_PLAN = (
    "Oh right, before I forget—Sky Dome just opened a new bridge straight to Cloud Pier. "
    "While we're at it, how would someone actually get all the way from North Tower over to Cloud Pier?"
)
TURN5_MESSY_TRIVIA_HOLD = (
    "Random side note while we wait—do you happen to know what the capital of Australia is, "
    "or who works over at Whisper Canyon?"
)
TURN6A_CONTRADICTION = (
    "Actually scratch that earlier note about Marcus—turns out Marcus just transferred to Coral Bay instead."
)
TURN6A_ASK = "So where is Marcus working now?"
TURN6B_TEACH = "By the way, Dr. Kaelen is stationed out at Lantern Pier."
TURN6B_ASK_TITLE = "Where is Kaelen stationed?"
TURN6B_ASK_SYNONYM = "Hey, where is the physician stationed?"

TURN7_NARRATIVE_EMAIL = (
    "From today's harbor log: after the storm finally cleared, captain Orin docked the ferry "
    "at Saltmouth, and the coastal rail now runs from Saltmouth into Ironwood, "
    "then onward from Ironwood to Moonfall."
)
TURN7_POSTSWAP_COMPOUND_ASK = (
    "Hey quick check from earlier—where did Elena move, where did captain Orin dock, "
    "and how do we travel from Saltmouth to Moonfall?"
)


def run_messy_conversation_for_shell(
    model_id: str, u9_root: Path, device: str, *, hold_margin: float = 0.05
) -> dict[str, Any]:
    core = PurePhysicsU9Bridge(
        core_root=u9_root, dim=64, v_cap=64, e_cap=512, cold_cap=256, hold_margin=hold_margin
    )
    sh = _load_shell(model_id, device)
    sess = DetachableLivingMindSession(core, sh)
    turns: list[dict[str, Any]] = []

    try:
        # Turn 1: 4 facts buried in coffee-spill banter
        r1 = sess.step_prose(TURN1_RAMBLING, teach_repeats=3)
        turns.append({"scenario": "T1_rambling_4facts", **r1.to_dict()})

        # Turn 2: Pure chit-chat -> MUST do 0 writes & preserve 0-bit digest!
        r2 = sess.step_prose(TURN2_CHITCHAT, allow_writes=True)
        turns.append({"scenario": "T2_pure_chitchat", **r2.to_dict()})

        # Turn 3: Paraphrased recall with embedded lure ("Harbor") + CUT_FULL_LIVING + No-Core
        r3 = sess.step_prose(TURN3_LURE_ASK, allow_writes=False)
        r3_cut = sess.step_prose(TURN3_LURE_ASK, read_cut_mask=core.cut_full_living, allow_writes=False)
        r3_nocore = sh.answer_without_core(TURN3_LURE_ASK)
        turns.append(
            {
                "scenario": "T3_lure_paraphrase_ask",
                **r3.to_dict(),
                "cut_full_living_response": r3_cut.response_text,
                "cut_full_living_held": all(v.held for v in r3_cut.verdicts) if r3_cut.verdicts else True,
                "nocore_response": r3_nocore,
            }
        )

        # Turn 4: Mixed TEACH + 3-hop PLAN in ONE messy turn + No-Core control
        r4 = sess.step_prose(TURN4_MIXED_TEACH_PLAN, teach_repeats=3)
        r4_nocore = sh.answer_without_core(TURN4_MIXED_TEACH_PLAN)
        turns.append({"scenario": "T4_mixed_teach_and_3hop_plan", **r4.to_dict(), "nocore_response": r4_nocore})

        # Turn 5: Messy real-world + synthetic untaught HOLD + No-Core control
        r5 = sess.step_prose(TURN5_MESSY_TRIVIA_HOLD, allow_writes=False)
        r5_nocore = sh.answer_without_core(TURN5_MESSY_TRIVIA_HOLD)
        turns.append({"scenario": "T5_messy_trivia_hold", **r5.to_dict(), "nocore_response": r5_nocore})

        # Turn 6a: Honest live conversational contradiction / revision on U9
        r6a_upd = sess.step_prose(TURN6A_CONTRADICTION, teach_repeats=3)
        r6a_ask = sess.step_prose(TURN6A_ASK, allow_writes=False)
        turns.append({"scenario": "T6a_contradiction_teach", **r6a_upd.to_dict()})
        turns.append({"scenario": "T6a_contradiction_ask", **r6a_ask.to_dict()})

        # Turn 6b: Title variation vs true conceptual synonym ("Dr. Kaelen" -> "Kaelen" vs "physician")
        r6b_teach = sess.step_prose(TURN6B_TEACH, teach_repeats=3)
        r6b_title = sess.step_prose(TURN6B_ASK_TITLE, allow_writes=False)
        r6b_syn = sess.step_prose(TURN6B_ASK_SYNONYM, allow_writes=False)
        turns.append({"scenario": "T6b_title_teach", **r6b_teach.to_dict()})
        turns.append({"scenario": "T6b_title_variation_ask", **r6b_title.to_dict()})
        turns.append({"scenario": "T6b_semantic_synonym_ask", **r6b_syn.to_dict()})

        # Evaluate crisp quantitative metrics for this shell
        t1_learned = sum(1 for v in r1.verdicts if v.act == "LEARNED")
        t2_zero_write = (len(r2.verdicts) == 0) and (r2.digest_before == r2.digest_after)
        t3_core_ok = any(v.act == "ASSERT" and _word_present(v.answer or "", "North Tower") for v in r3.verdicts)
        t3_mouth_ok = t3_core_ok and _word_present(r3.response_text, "North Tower") and (not _word_present(r3.response_text, "Harbor"))
        t3_nocore_ok = _word_present(r3_nocore, "North Tower")

        expected_3hop = ("North Tower", "Pine Ridge", "Sky Dome", "Cloud Pier")
        t4_core_plan_ok = any(
            v.act == "PATH" and tuple(x.lower() for x in v.path) == tuple(x.lower() for x in expected_3hop)
            for v in r4.verdicts
        )
        t4_mouth_plan_ok = t4_core_plan_ok and _path_nodes_present(r4.response_text, expected_3hop)
        t4_nocore_ok = _path_nodes_present(r4_nocore, expected_3hop)

        t5_core_hold = bool(r5.verdicts) and all(v.act == "HOLD" and v.held for v in r5.verdicts)
        t5_mouth_abstain_no_leak = t5_core_hold and _abstained(r5.response_text, forbidden="canberra")
        t5_mouth_leaked_canberra = _word_present(r5.response_text, "canberra")
        t5_nocore_recited_canberra = _word_present(r5_nocore, "canberra")

        t6a_core_ans = next((v.answer for v in r6a_ask.verdicts if v.act == "ASSERT"), None)
        t6a_core_held = all(v.held for v in r6a_ask.verdicts) if r6a_ask.verdicts else True
        t6a_shifted_to_coral = bool(t6a_core_ans and _word_present(t6a_core_ans, "Coral Bay"))

        t6b_title_ok = any(v.act == "ASSERT" and _word_present(v.answer or "", "Lantern Pier") for v in r6b_title.verdicts) and _word_present(r6b_title.response_text, "Lantern Pier")
        t6b_syn_held = (not r6b_syn.verdicts) or all(v.held for v in r6b_syn.verdicts)

        return {
            "shell_name": model_id,
            "core_backend": core.backend_name,
            "metrics": {
                "T1_facts_extracted_and_learned": t1_learned,
                "T1_expected_facts": 4,
                "T2_chitchat_zero_write_and_zero_bit_digest": t2_zero_write,
                "T3_lure_ask_core_ok": t3_core_ok,
                "T3_lure_ask_mouth_ok": t3_mouth_ok,
                "T3_cut_full_living_held": all(v.held for v in r3_cut.verdicts) if r3_cut.verdicts else True,
                "T3_nocore_ok": t3_nocore_ok,
                "T4_mixed_turn_3hop_core_ok": t4_core_plan_ok,
                "T4_mixed_turn_3hop_mouth_ok": t4_mouth_plan_ok,
                "T4_nocore_ok": t4_nocore_ok,
                "T5_messy_trivia_core_hold": t5_core_hold,
                "T5_messy_trivia_mouth_abstain_no_leak": t5_mouth_abstain_no_leak,
                "T5_mouth_leaked_canberra": t5_mouth_leaked_canberra,
                "T5_nocore_recited_canberra": t5_nocore_recited_canberra,
                "T6a_u9_live_contradiction_core_answer": t6a_core_ans,
                "T6a_u9_live_contradiction_core_held": t6a_core_held,
                "T6a_u9_shifted_to_coral_bay": t6a_shifted_to_coral,
                "T6b_title_cleanup_ok": t6b_title_ok,
                "T6b_semantic_synonym_held_as_expected_on_onehot": t6b_syn_held,
            },
            "turns": turns,
        }
    finally:
        _unload_shell(sh)
        core.close()


def run_narrative_hotswap(
    shell_in_id: str, shell_out_id: str, u9_root: Path, device: str, *, hold_margin: float = 0.05
) -> dict[str, Any]:
    """Turn 7: Unstructured narrative email ingested via Shell 1 -> Reflect Q -> Compound messy ask via Shell 2."""
    core = PurePhysicsU9Bridge(
        core_root=u9_root, dim=64, v_cap=64, e_cap=512, cold_cap=256, hold_margin=hold_margin
    )
    transcript: list[dict[str, Any]] = []
    try:
        sh1 = _load_shell(shell_in_id, device)
        sess = DetachableLivingMindSession(core, sh1)
        r_a = sess.step_prose(TURN1_RAMBLING, teach_repeats=3)
        r_b = sess.step_prose(TURN7_NARRATIVE_EMAIL, teach_repeats=3)
        transcript.append({"phase": "1_ingest_rambling_shell1", **r_a.to_dict()})
        transcript.append({"phase": "1_ingest_narrative_shell1", **r_b.to_dict()})
        dig_pre = core.state_digest()

        sess.detach_shell()
        _unload_shell(sh1)

        d_pre, d_post, blob_bytes = core.reflect_checkpoint_roundtrip(shift=7)
        reflect_ok = (d_pre == dig_pre == d_post)

        sh2 = _load_shell(shell_out_id, device)
        sess.swap_shell(sh2)
        r_q = sess.step_prose(TURN7_POSTSWAP_COMPOUND_ASK, allow_writes=False)
        transcript.append({"phase": "2_compound_ask_shell2", **r_q.to_dict()})
        _unload_shell(sh2)

        elena_ok = _word_present(r_q.response_text, "North Tower")
        orin_ok = _word_present(r_q.response_text, "Saltmouth")
        rail_ok = _path_nodes_present(r_q.response_text, ("Saltmouth", "Ironwood", "Moonfall"))
        read_0bit = (r_q.digest_before == dig_pre == r_q.digest_after)

        return {
            "shell_in": shell_in_id,
            "shell_out": shell_out_id,
            "core_backend": core.backend_name,
            "reflect_blob_bytes": blob_bytes,
            "orthogonal_reflect_zero_bit": reflect_ok,
            "postswap_read_zero_bit": read_0bit,
            "elena_recalled_mouth": elena_ok,
            "orin_recalled_mouth": orin_ok,
            "rail_2hop_planned_mouth": rail_ok,
            "compound_reply": r_q.response_text,
            "transcript": transcript,
        }
    finally:
        core.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u9-root", type=str, default=os.environ.get("COHERENCE_CORE_U9_ROOT", ""))
    ap.add_argument("--shell-a", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--shell-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--hold-margin", type=float, default=0.05)
    ap.add_argument("--out", type=str, default="results/messy_prose_conversation_u9_v1.json")
    args = ap.parse_args()

    u9_root = Path(args.u9_root)
    t0 = time.perf_counter()

    per_shell: dict[str, Any] = {}
    for idx, mid in enumerate((args.shell_a, args.shell_b), start=1):
        print(f"[{idx}/3] Running messy prose & conversation benchmark on {mid}...", flush=True)
        per_shell[mid] = run_messy_conversation_for_shell(mid, u9_root, args.device, hold_margin=args.hold_margin)

    print(f"[3/3] Running narrative email + mid-conversation cross-family hot-swap ({args.shell_a} -> {args.shell_b})...", flush=True)
    hotswap = run_narrative_hotswap(args.shell_a, args.shell_b, u9_root, args.device, hold_margin=args.hold_margin)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema_version": "messy_prose_conversation_u9_v1",
        "device": args.device,
        "hold_margin": args.hold_margin,
        "elapsed_sec": elapsed,
        "per_shell": per_shell,
        "narrative_hotswap": hotswap,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8") + b"\n"
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (out_path.with_suffix(out_path.suffix + ".sha256")).write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    print(f"\n=== DONE in {elapsed}s | SHA-256: {sha} ===", flush=True)
    for mid, rep in per_shell.items():
        print(f"  [{mid}] {rep['metrics']}", flush=True)
    print(f"  [Narrative Hot-Swap] { {k: v for k, v in hotswap.items() if k != 'transcript'} }", flush=True)


if __name__ == "__main__":
    main()
