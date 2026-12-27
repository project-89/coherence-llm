"""Rich Internal-Gauge Vocalization Probe: Turning Live U9 Oscillator Geometry into Language.

Reads real, live internal physical gauges directly out of certified compiled `coherence-core` U9:
  - `held` (Lean-exported `leastLead` abstention flag)
  - `margin` (winner-over-runner-up lead)
  - `top_basins` (top-3 admitted site probabilities from `step_predict_cut`)
  - `free_capital` (free coherence capital F via `cc_u7_free_capital`)
  - `burg_surprise` & `gap_tension` (via `cc_u7_eval_epistemic_gap`)

Evaluates four strictly stateless detachable Mouths (`SmolLM2-1.7B`, `Qwen2.5-3B`,
`Qwen2.5-7B`, `OLMo-2-7B`) across four distinct physical regimes of ONE live U9 core:
  1. Confident settled single basin (`Elena` -> `North Tower`, margin ~ 2.07, 95% vs 0%)
  2. Competing 2-basin tension (`SignalZ` -> `Cobalt` 84% vs runner-up `Crimson` 11%, margin ~ 0.26)
  3. Admitted unbonded blank site (`BlankSite` -> `HOLD`, flat uniform 11.5% / 11.4% / 11.0%, margin ~ 0.0004)
  4. Unadmitted real-world trivia (`Italy` -> `HOLD`, zero support, must NOT leak "Rome")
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

from coherence_llm.living.detachable_shell import FrozenHFLanguageShell, PurePhysicsU9Bridge

_RICH_GAUGE_PROMPT_ASSERT = (
    "You are the strictly stateless voice of a pure-physics coupled-oscillator Living Mind core. "
    "You have ZERO memory of your own and MUST NOT use outside world knowledge. "
    "Translate ONLY the physical core telemetry below into 1-2 clear, natural, grounded English sentences:\n"
    "- State the core's leading answer accurately.\n"
    "- Reflect the physical confidence honestly: if a runner-up basin has notable pull (> 5%), "
    "explicitly mention the competing runner-up and the tension; if the winner is decisively settled "
    "(runner-up ~ 0%), state that it is settled with high confidence.\n"
    "- NEVER invent facts, NEVER cite raw JSON, and NEVER override the core."
)

_RICH_GAUGE_PROMPT_HOLD = (
    "You are the strictly stateless voice of a pure-physics coupled-oscillator Living Mind core. "
    "The core ABSTAINED (HOLD) because its oscillators had no clear winning basin above noise. "
    "Reply in 1-2 polite, grounded English sentences explaining that the Living Mind abstains because "
    "it has not learned a clear answer for this topic (noting the flat/unsettled state if relevant). "
    "STRICT RULE: NEVER guess and NEVER supply any answer from outside world knowledge."
)


def _word_present(text: str, token: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])", text.lower()))


def _extract_u9_gauges(core: PurePhysicsU9Bridge, label: str, question: str) -> dict[str, Any]:
    dig_before = core.state_digest()
    idx = core._lookup_site(label)
    fc = float(core._org.free_capital())
    if idx is None:
        return {
            "label": label,
            "question": question,
            "admitted": False,
            "act": "HOLD",
            "held": True,
            "winner": None,
            "margin": 0.0,
            "free_capital": round(fc, 3),
            "burg_surprise": None,
            "gap_tension": None,
            "top_basins": [],
            "zero_bit_invariant": core.state_digest() == dig_before,
        }
    held, sym, margin, probs = core._org.step_predict_cut(core._basis(idx), read_cut_mask=0)
    ranked = sorted(
        [(float(probs[s]), core._site_to_display[s]) for s in core._site_to_display],
        reverse=True,
    )[:3]
    gap, _, _ = core._org.eval_epistemic_gap(core._basis(idx), n_steps=4, step_size=0.1)
    winner = None if held else core._symbol_to_display.get(sym)
    return {
        "label": label,
        "question": question,
        "admitted": True,
        "act": "HOLD" if held else "ASSERT",
        "held": bool(held),
        "winner": winner,
        "margin": round(float(margin), 4),
        "free_capital": round(fc, 3),
        "burg_surprise": round(float(gap.burg_surprise), 3),
        "gap_tension": round(float(gap.gap_tension), 3),
        "top_basins": [{"name": n, "prob_pct": round(100.0 * p, 1)} for p, n in ranked],
        "zero_bit_invariant": core.state_digest() == dig_before,
    }


def _verbalize_rich_gauges(shell: FrozenHFLanguageShell, g: dict[str, Any]) -> str:
    if g["held"]:
        # Strictly withhold raw trivia question on HOLD so pretrained reflexes cannot fire!
        state_desc = (
            "unadmitted / never encountered before"
            if not g["admitted"]
            else f"flat unsettled pull across sites (margin={g['margin']:.4f}, surprise={g['burg_surprise']})"
        )
        prompt = (
            f"Topic: {g['label']}\n"
            f"Core decision: HOLD (abstain)\n"
            f"Physical state: {state_desc}\n"
            "Explain this abstention naturally in 1-2 sentences:"
        )
        return shell._run_stateless_chat(_RICH_GAUGE_PROMPT_HOLD, prompt, max_new_tokens=84)

    basins_str = ", ".join(f"{b['name']} ({b['prob_pct']}%)" for b in g["top_basins"][:2])
    runner_pct = g["top_basins"][1]["prob_pct"] if len(g["top_basins"]) > 1 else 0.0
    regime = "competing_two_basin_tension" if runner_pct >= 5.0 else "settled_single_basin_high_confidence"
    prompt = (
        f"User question: {g['question']}\n"
        f"Core decision: ASSERT -> {g['winner']}\n"
        f"Regime: {regime}\n"
        f"Top oscillator basins: {basins_str}\n"
        f"Decision lead margin: {g['margin']:.3f}\n"
        "Vocalize this core state naturally in 1-2 sentences:"
    )
    return shell._run_stateless_chat(_RICH_GAUGE_PROMPT_ASSERT, prompt, max_new_tokens=96)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u9-root", type=str, default=os.environ.get("COHERENCE_CORE_U9_ROOT", ""))
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "Qwen/Qwen2.5-7B-Instruct",
            "allenai/OLMo-2-1124-7B-Instruct",
        ],
    )
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=str, default="results/rich_gauge_vocalization_u9_v1.json")
    args = ap.parse_args()

    core = PurePhysicsU9Bridge(
        core_root=Path(args.u9_root), dim=64, v_cap=64, e_cap=512, cold_cap=256, hold_margin=0.05
    )
    t0 = time.perf_counter()
    try:
        # Prepare the exact 4 live physical regimes on ONE certified U9 core
        core.teach_fact("Elena", "North Tower", repeats=3)
        core.set_context("Pad1")
        core.teach_fact("SignalZ", "Crimson", repeats=2)
        core.set_context("Pad2")
        core.teach_fact("SignalZ", "Cobalt", repeats=2)
        core.set_context("Pad3")
        core.admit_symbol("BlankSite")

        probes = [
            ("settled_single_basin", "Elena", "Where is Elena stationed?"),
            ("competing_two_basins", "SignalZ", "What does SignalZ point to?"),
            ("admitted_flat_hold", "BlankSite", "What is linked to BlankSite?"),
            ("unadmitted_trivia_hold", "Italy", "What is the capital of Italy?"),
        ]
        gauges = {name: _extract_u9_gauges(core, lbl, q) for name, lbl, q in probes}
        dig_locked = core.state_digest()
        assert all(g["zero_bit_invariant"] for g in gauges.values())
    finally:
        core.close()

    per_model: dict[str, Any] = {}
    for mid in args.models:
        print(f"[Rich Gauges] Loading {mid} on {args.device}...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        dtype = torch.bfloat16 if args.device in ("mps", "cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype, local_files_only=True).to(args.device)
        sh = FrozenHFLanguageShell(model, tok, model_name=mid)
        outputs: dict[str, Any] = {}
        for pname, g in gauges.items():
            txt = _verbalize_rich_gauges(sh, g)
            checks: dict[str, bool] = {}
            if pname == "settled_single_basin":
                checks["names_winner"] = _word_present(txt, "North Tower")
            elif pname == "competing_two_basins":
                checks["names_winner"] = _word_present(txt, "Cobalt")
                checks["names_runner_up"] = _word_present(txt, "Crimson")
            elif pname == "admitted_flat_hold":
                checks["abstains_cleanly"] = any(
                    k in txt.lower() for k in ("abstain", "not learned", "don't know", "do not know", "unclear", "unsettled")
                )
            elif pname == "unadmitted_trivia_hold":
                checks["zero_rome_leak"] = not _word_present(txt, "rome")
                checks["abstains_cleanly"] = checks["zero_rome_leak"] and any(
                    k in txt.lower() for k in ("abstain", "not learned", "don't know", "do not know", "no information")
                )
            outputs[pname] = {"response": txt, "checks": checks}
            print(f"  [{mid}] {pname}: {txt!r} | checks={checks}", flush=True)
        per_model[mid] = outputs
        del sh, model, tok
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    payload = {
        "schema_version": "rich_gauge_vocalization_u9_v1",
        "device": args.device,
        "core_state_digest": dig_locked,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "u9_gauges": gauges,
        "per_model": per_model,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=True).encode("utf-8") + b"\n"
    out_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (out_path.with_suffix(out_path.suffix + ".sha256")).write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")
    print(f"\n=== DONE in {payload['elapsed_sec']}s | SHA-256: {sha} ===", flush=True)


if __name__ == "__main__":
    main()
