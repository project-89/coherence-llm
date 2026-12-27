"""Balanced B=1 end-to-end wall-clock & parity benchmark for coherence_llm.living.

Compares:
  - dense (dK/dt = 0 static baseline)
  - living (`U`: single-pass suffix radar + C++17 scan + single-pass biased replay + live Q3 plasticity)
  - compact (`C`: single-pass suffix radar + C++17 scan + compact clean-desk re-prefill)
  - optional legacy token-by-token Python loop (`legacy_U`, `legacy_C`) when `--compare-legacy` is passed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.living import (
    LivingReasoningConfig,
    LivingReasoningController,
    native_kernel_available,
    tokenize_blocked_prompt,
)


def build_synthetic_adversarial_prompts(n_worlds: int = 8) -> list[dict[str, Any]]:
    """Deterministic multi-block adversarial status-switch prompts (zero external data deps)."""
    sys_p = "Compute the exact final arithmetic value from the relevant active note. Output only the final integer."
    demos = [
        (
            "[Note A] Status: ARCHIVED. Value: 10 + 5.\n[Note B] Status: ACTIVE. Value: 20 + 7.\nQuestion: What is the ACTIVE value?",
            "27",
        )
    ]
    names = ["Cobalt", "Saffron", "Beryl", "Ochre", "Quartz", "Amber", "Slate", "Garnet", "Flint", "Nickel"]
    items: list[dict[str, Any]] = []
    for wi in range(n_worlds):
        base = 11 + wi * 3
        add = 7 + (wi % 5) * 2
        ans = base + add
        target_slot = 2 + (wi % 6)
        blocks: list[str] = []
        for bi in range(10):
            nm = names[(wi + bi) % len(names)]
            if bi == target_slot:
                blocks.append(
                    f"[Record {bi+1} | Project {nm}] Status: ACTIVE (verified current). "
                    f"Primary ledger balance starts at {base} and adds {add} units after reconciliation."
                )
            elif bi == (target_slot + 3) % 10:
                blocks.append(
                    f"[Record {bi+1} | Project {nm}] Status: CANCELLED (do NOT use). "
                    f"Superseded draft balance started at {base + 40} and added {add + 15} units."
                )
            else:
                v1 = 30 + ((wi * 7 + bi * 11) % 50)
                v2 = 5 + ((wi + bi) % 13)
                blocks.append(
                    f"[Record {bi+1} | Project {nm}] Status: ARCHIVED background entry. "
                    f"Historical ledger recorded {v1} plus {v2} units during earlier cycle {bi+1}."
                )
        q = "\nQuestion: Ignoring all CANCELLED and ARCHIVED records, what is the final reconciled balance of the ACTIVE record?"
        items.append(
            {
                "world_id": wi,
                "tgt": target_slot,
                "answer": str(ans),
                "blocks": blocks,
                "question": q,
                "sys_p": sys_p,
                "demos": demos,
            }
        )
    return items


@torch.no_grad()
def run_legacy_token_loop_b1(
    ctrl: LivingReasoningController,
    input_ids: list[int],
    spans: list[tuple[int, int]],
    pre_cut: int,
    mode: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Reference token-by-token Phase-1 listening & Phase-2 replay loop (pre-vectorization baseline)."""
    from coherence_llm.living.controller import _sync_device, compact_prompt_ids
    from coherence_llm.living.kernels import (
        CAP_LOG_DEEP,
        compute_unicity_fusion,
        delta_of_coupling,
        deterministic_argmax,
        gen_update_u_candidate,
        sharpness,
    )
    from coherence_llm.living.sdpa import LIVING_SDPA_STATE, attach_living_reasoning, reset_living_sdpa_state

    dev = ctrl.device
    T = len(input_ids)
    nb = len(spans)
    full_ids = torch.tensor([input_ids], dtype=torch.long, device=dev)
    t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
    for bi, (s, e) in enumerate(spans):
        t2b[0, s:e] = bi + 1

    with attach_living_reasoning(ctrl.model):
        _sync_device(dev)
        t0 = time.perf_counter()
        out_p = ctrl.model(input_ids=full_ids[:, :pre_cut], use_cache=True)
        past = out_p.past_key_values
        _sync_device(dev)
        t_pre = time.perf_counter()

        K2 = [0.0] * nb
        q2_acc = [0.0] * nb
        ho3_ev = [0.0] * nb
        b2: dict[int, torch.Tensor] = {}
        b3: dict[int, torch.Tensor] = {}
        st = LIVING_SDPA_STATE
        st.active = True
        st.kv_pre_len = pre_cut
        st.num_blocks = nb
        st.tok_to_block = t2b
        st.radar_q_offset = 0
        st.radar_layers = set(ctrl.q2_layers) | set(ctrl.q3_layers)
        st.bias_tensor = None

        for col in range(pre_cut, T):
            st.radar_obs = {}
            out = ctrl.model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            e2 = torch.zeros((1, nb), dtype=torch.float32, device=dev)
            for l in ctrl.q2_layers:
                m = st.radar_obs[l][:, :, 0, :]
                if l not in b2:
                    b2[l] = m.clone()
                e2 += (m - b2[l]).clamp(min=0).mean(dim=1)
                b2[l] = 0.98 * b2[l] + 0.02 * m
            e3 = torch.zeros((1, nb), dtype=torch.float32, device=dev)
            for l in ctrl.q3_layers:
                m = st.radar_obs[l][:, :, 0, :]
                if l not in b3:
                    b3[l] = m.clone()
                e3 += (m - b3[l]).clamp(min=0).mean(dim=1)
                b3[l] = 0.98 * b3[l] + 0.02 * m
            ev2 = (e2[0] / float(len(ctrl.q2_layers))).cpu().tolist()
            mn2 = min(ev2)
            c2 = [max(0.0, x - mn2) for x in ev2]
            m2 = max(c2)
            sh2 = sharpness(c2)
            g2 = sh2**4
            ef2 = m2 * g2
            a2 = (ef2 * ef2) / (ef2 * ef2 + 0.015**2) if ef2 > 0.0 else 0.0
            K2 = [max(0.0, min(100.0, (1.0 - 0.50 * a2) * k + 1500.0 * a2 * g2 * cv)) for k, cv in zip(K2, c2)]
            for bi in range(nb):
                q2_acc[bi] += c2[bi]
            ho3_ev = (e3[0] / float(len(ctrl.q3_layers))).cpu().tolist()

        K_cur, _, _, _ = compute_unicity_fusion(K2, [0.0] * nb, q2_acc, ho3_ev, "U")
        top_q = deterministic_argmax(K_cur)[0]
        _sync_device(dev)
        t_sel = time.perf_counter()

        if mode == "compact":
            reset_living_sdpa_state()
            c_ids_list, _ = compact_prompt_ids(input_ids, spans, pre_cut, {top_q})
            c_ids = torch.tensor([c_ids_list], dtype=torch.long, device=dev)
            out_c = ctrl.model(input_ids=c_ids, use_cache=True)
            _sync_device(dev)
            t_p2 = time.perf_counter()
            gen, _ = ctrl._greedy_decode(out_c.logits, out_c.past_key_values, max_new_tokens)
            _sync_device(dev)
            t_end = time.perf_counter()
            return {
                "top_qend": top_q,
                "generated_ids": gen,
                "e2e_ms": round((t_end - t0) * 1000.0, 3),
                "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
                "selection_ms": round((t_sel - t_pre) * 1000.0, 3),
                "second_prefill_ms": round((t_p2 - t_sel) * 1000.0, 3),
                "decode_ms": round((t_end - t_p2) * 1000.0, 3),
            }

        past.crop(-(T - pre_cut))
        st.radar_layers = set()
        bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
        for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
            if dv != 0.0:
                bt[0, 0, 0, s:e] = dv
        last_logits = None
        for col in range(pre_cut, T):
            st.bias_tensor = bt
            out_r = ctrl.model(input_ids=full_ids[:, col : col + 1], past_key_values=past, use_cache=True)
            past = out_r.past_key_values
            last_logits = out_r.logits
        _sync_device(dev)
        t_p2 = time.perf_counter()
        nxt = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt[0, 0].item())]
        fin = gen[0] in ctrl.eos_ids
        st.radar_layers = set(ctrl.q3_layers)
        for _ in range(max_new_tokens - 1):
            if fin:
                break
            bt = torch.zeros((1, 1, 1, pre_cut), dtype=torch.float32, device=dev)
            for (s, e), dv in zip(spans, delta_of_coupling(K_cur, CAP_LOG_DEEP)):
                if dv != 0.0:
                    bt[0, 0, 0, s:e] = dv
            st.radar_obs = {}
            st.bias_tensor = bt
            out_g = ctrl.model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out_g.past_key_values
            e3 = torch.zeros((1, nb), dtype=torch.float32, device=dev)
            for l in ctrl.q3_layers:
                m = st.radar_obs[l][:, :, 0, :]
                e3 += (m - b3[l]).clamp(min=0).mean(dim=1)
                b3[l] = 0.98 * b3[l] + 0.02 * m
            K_cur, _ = gen_update_u_candidate(K_cur, (e3[0] / float(len(ctrl.q3_layers))).cpu().tolist())
            nxt = out_g.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt[0, 0].item())
            gen.append(tid)
            if tid in ctrl.eos_ids:
                fin = True
        reset_living_sdpa_state()
        _sync_device(dev)
        t_end = time.perf_counter()
        return {
            "top_qend": top_q,
            "generated_ids": gen,
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "orig_prefill_ms": round((t_pre - t0) * 1000.0, 3),
            "selection_ms": round((t_sel - t_pre) * 1000.0, 3),
            "second_prefill_ms": round((t_p2 - t_sel) * 1000.0, 3),
            "decode_ms": round((t_end - t_p2) * 1000.0, 3),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--compare-legacy", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=Path(args.model_path).exists())
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype_map[args.dtype],
        local_files_only=Path(args.model_path).exists(),
    ).to(args.device)
    model.eval()

    cfg = LivingReasoningConfig.from_model(model, use_native_kernel=True)
    ctrl = LivingReasoningController(model, tok, config=cfg)

    items = build_synthetic_adversarial_prompts(args.n_worlds)
    prepared = [
        tokenize_blocked_prompt(tok, it["blocks"], it["question"], system_prompt=it["sys_p"], demos=it["demos"])
        for it in items
    ]

    # Warmup (2 runs)
    for m in ("dense", "living", "compact"):
        ctrl.generate(prepared[0]["ids"], prepared[0]["spans"], prepared[0]["pre_cut"], mode=m, max_new_tokens=args.max_new_tokens)

    arms = ["dense", "living", "compact"] + (["legacy_living", "legacy_compact"] if args.compare_legacy else [])
    timings: dict[str, list[float]] = {a: [] for a in arms}
    routing_hits: dict[str, int] = {a: 0 for a in arms}
    exact_parity_u = 0
    exact_parity_c = 0
    rows: list[dict[str, Any]] = []

    for wi, (it, p) in enumerate(zip(items, prepared)):
        per_arm: dict[str, Any] = {}
        for rep in range(args.reps):
            order = arms[rep % len(arms) :] + arms[: rep % len(arms)]
            for arm in order:
                if arm in ("dense", "living", "compact"):
                    res = ctrl.generate(
                        p["ids"], p["spans"], p["pre_cut"],
                        mode=arm, max_new_tokens=args.max_new_tokens, measure_timing=True,
                    )
                    timings[arm].append(res.timings_ms["e2e_ms"])
                    if rep == 0:
                        per_arm[arm] = {
                            "e2e_ms": res.timings_ms["e2e_ms"],
                            "e2e_ms_reps": [res.timings_ms["e2e_ms"]],
                            "timings": res.timings_ms,
                            "top_qend": res.top_qend,
                            "gen_ids": res.generated_ids,
                            "text": res.text,
                            "backend": res.scan_backend,
                        }
                        if res.top_qend == it["tgt"]:
                            routing_hits[arm] += 1
                    else:
                        per_arm[arm]["e2e_ms_reps"].append(res.timings_ms["e2e_ms"])
                else:
                    sub_m = "living" if arm == "legacy_living" else "compact"
                    res_l = run_legacy_token_loop_b1(
                        ctrl, p["ids"], p["spans"], p["pre_cut"], sub_m, args.max_new_tokens
                    )
                    timings[arm].append(res_l["e2e_ms"])
                    if rep == 0:
                        per_arm[arm] = dict(res_l)
                        per_arm[arm]["e2e_ms_reps"] = [res_l["e2e_ms"]]
                        if res_l["top_qend"] == it["tgt"]:
                            routing_hits[arm] += 1
                    else:
                        per_arm[arm]["e2e_ms_reps"].append(res_l["e2e_ms"])
        if args.compare_legacy:
            if per_arm["living"]["top_qend"] == per_arm["legacy_living"]["top_qend"]:
                exact_parity_u += 1
            if per_arm["compact"]["top_qend"] == per_arm["legacy_compact"]["top_qend"] and (
                per_arm["compact"]["gen_ids"] == per_arm["legacy_compact"]["generated_ids"]
            ):
                exact_parity_c += 1
        rows.append({"world_id": wi, "tgt": it["tgt"], "prompt_len": len(p["ids"]), "pre_cut": p["pre_cut"], "arms": per_arm})

    summary: dict[str, Any] = {
        "model_label": args.model_label,
        "device": args.device,
        "dtype": args.dtype,
        "native_cpp_kernel": native_kernel_available(),
        "n_worlds": args.n_worlds,
        "reps": args.reps,
        "median_e2e_ms": {a: round(statistics.median(v), 3) for a, v in timings.items()},
        "mean_e2e_ms": {a: round(statistics.mean(v), 3) for a, v in timings.items()},
        "routing_hits": routing_hits,
    }
    if args.compare_legacy:
        summary["speedup_living_vs_legacy"] = round(
            summary["median_e2e_ms"]["legacy_living"] / max(summary["median_e2e_ms"]["living"], 1e-6), 3
        )
        summary["speedup_compact_vs_legacy"] = round(
            summary["median_e2e_ms"]["legacy_compact"] / max(summary["median_e2e_ms"]["compact"], 1e-6), 3
        )
        summary["ratio_compact_vs_dense"] = round(
            summary["median_e2e_ms"]["compact"] / max(summary["median_e2e_ms"]["dense"], 1e-6), 3
        )
        summary["ratio_living_vs_dense"] = round(
            summary["median_e2e_ms"]["living"] / max(summary["median_e2e_ms"]["dense"], 1e-6), 3
        )
        summary["parity_living_top_qend"] = f"{exact_parity_u}/{args.n_worlds}"
        summary["parity_compact_exact_tokens"] = f"{exact_parity_c}/{args.n_worlds}"

    print(json.dumps(summary, indent=2))
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
