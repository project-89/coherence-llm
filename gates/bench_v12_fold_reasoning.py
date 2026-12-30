"""Goal B (`v1.2`) Confirmatory Long-Context Pure-Geometry Reasoning Benchmark Gate.

Evaluates unified ``FoldReasoningEngine`` (Phases B1 Wavefront Relay + B2 PR/Margin Uncertainty-Driven
Mirror-Symmetric Silent Deliberation + B3 Causal Coherence-Boundary Snapping) directly on top of an
already-prefilled ``FoldKVCache`` (3-bit KIVI cold archive + 4-bit Clean Pre-RoPE IR sub-block radar),
optionally paired with ``v1.1`` native bit-packed ``PackedTQLinear`` weights.

SCIENTIFIC RIGOR & ZERO-ORACLE GUARANTEES:
  1. 100% blind operation: ``FoldReasoningEngine`` receives ONLY the prefilled ``FoldKVCache``,
     raw ``doc_ids``, and ``question_ids`` — ZERO clue positions, ZERO paragraph boundaries,
     ZERO task labels, ZERO regex/text routing, and ZERO neural training.
  2. Strictly disjoint entity vocabularies from ``discover_fold_radar_layers`` synthetic probes.
  3. Exact 7-arm head-to-head controls on IDENTICAL real PG-19 book haystacks:
       - ``window_only_k0``         : Strict zero-leakage floor (must score 0.0%)
       - ``exact_full_kv``          : Uncompressed full-KV ceiling (where VRAM permits)
       - ``foldkv_single_pass``     : Production v1.1 single-pass FoldKVCache baseline
       - ``yoked_random_desk``      : Matched-block-count random Clean-Desk causal control
       - ``fold_reasoning_b1_only`` : Ablation (B1 Wavefront only, identical seam_halo=4, probe_seam=0)
       - ``fold_reasoning_b1_b2``   : Ablation (B1 Wavefront + B2 Mirror Delib, NO B3 snapping)
       - ``fold_reasoning_unified`` : Full Goal B (B1 + B2 + B3 coherence-boundary snapping)
  4. Five diverse reasoning regimes:
       - ``niah_single``      : Easy 1-hop passkey (tests B2 zero-waste early stopping)
       - ``vt_multihop_4``    : 4-hop scrambled variable chain (tests B1 multi-hop relay)
       - ``qa_multihop_3``    : 3-hop natural-prose entity synthesis (tests non-synthetic relay)
       - ``adv_negation_12``  : 12-record adversarial negation/contradiction (tests B2 Mirror Delib)
       - ``prose_seam_3hop``  : Header-free B=32 seam-straddling 3-hop prose (tests B3 snapping)

Usage:
  # Local <5s tiny CPU dry-run (zero downloads):
  PYTHONPATH=. python gates/bench_v12_fold_reasoning.py --dry-run-tiny

  # Cloud GPU 16K & 65K suite on Qwen3-4B-Base (native v1.1 packed weights + FoldKVCache):
  PYTHONPATH=. python gates/bench_v12_fold_reasoning.py \
      --model Qwen/Qwen3-4B-Base --pack-preset role --corpus /content/pg19_val.txt \
      --hist-len 16384 --n-trials 4 --output results/bench_v12_fold_reasoning_qwen3_4b_16k_t4.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from coherence_llm.living import (
    FoldReasoningConfig,
    FoldReasoningEngine,
    discover_fold_radar_layers,
)
from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from coherence_llm.runtime import pack_model_clr_tq
from gates.bench_ruler_honest import _fallback_filler_text, _pick_device


# 100% disjoint from anatomy_bands._SYN_ENTITY_A / _SYN_ENTITY_B / "Zortak"
_QA_CHAINS: tuple[tuple[str, str, str, str], ...] = (
    ("Dr. Elena Rostova", "the Meridian Archive", "the Bellweather Observatory", "Trondheim"),
    ("Prof. Matteo Conti", "the Solstice Ledger", "the Aldebaran Institute", "Trieste"),
    ("Dr. Kenji Takahashi", "the Halcyon Catalog", "the Kestrel Pavilion", "Kanazawa"),
    ("Dr. Amara Okafor", "the Horizon Folio", "the Cypress Library", "Windhoek"),
    ("Prof. Soren Lindholm", "the Borealis Index", "the Lantern Hall", "Gothenburg"),
    ("Dr. Nadia Benali", "the Calypso Registry", "the Cedar Conservatory", "Essaouira"),
)

_VT_VAR_SETS: tuple[tuple[str, str, str, str], ...] = (
    ("A1", "A2", "A3", "A4"),
    ("M1", "M2", "M3", "M4"),
    ("K1", "K2", "K3", "K4"),
    ("P1", "P2", "P3", "P4"),
    ("R1", "R2", "R3", "R4"),
    ("T1", "T2", "T3", "T4"),
)

_ADV_ENTITIES: tuple[str, ...] = (
    "Beacon Solis",
    "Station Borealis",
    "Relay Halcyon",
    "Vault Calypso",
    "Tower Veridian",
    "Outpost Albatross",
)

_NEG_STATUSES: tuple[str, ...] = ("former", "revoked", "superseded", "decommissioned")

# Strictly disjoint held-out confirmatory entity/variable/beacon tables (--split confirmatory).
# Zero overlap with dev tables above OR with anatomy_bands._SYN_ENTITY_A / _SYN_ENTITY_B / "Zortak".
_QA_CHAINS_CONF: tuple[tuple[str, str, str, str], ...] = (
    ("Dr. Clara Lindqvist", "the Vesper Codex", "the Tamarack Athenaeum", "Bergen"),
    ("Prof. Tariq Haddad", "the Equinoctial Register", "the Sycamore Pavilion", "Valletta"),
    ("Dr. Mei-Ling Zhou", "the Pelagic Compendium", "the Juniper Rotunda", "Sapporo"),
    ("Dr. Henrik Vestergaard", "the Astrolabe Folio", "the Alder Depository", "Aarhus"),
    ("Prof. Sofia Morales", "the Solstice Cartulary", "the Bramble Conservatory", "Bilbao"),
    ("Dr. Kwame Mensah", "the Monsoon Chronicle", "the Rowan Gallery", "Dakar"),
)

_VT_VAR_SETS_CONF: tuple[tuple[str, str, str, str], ...] = (
    ("B1", "B2", "B3", "B4"),
    ("D1", "D2", "D3", "D4"),
    ("G1", "G2", "G3", "G4"),
    ("H1", "H2", "H3", "H4"),
    ("N1", "N2", "N3", "N4"),
    ("W1", "W2", "W3", "W4"),
)

_ADV_ENTITIES_CONF: tuple[str, ...] = (
    "Sentinel Vesper",
    "Platform Equator",
    "Node Tamarack",
    "Bunker Sycamore",
    "Spire Pelagic",
    "Harbor Astrolabe",
)

_NEG_STATUSES_CONF: tuple[str, ...] = ("expired", "retired", "cancelled", "archived")


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_vram_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)
    return 0.0


def _reset_vram(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _ensure_filler_pool(tok: Any, corpus_text: str, min_tokens: int) -> list[int]:
    ids = tok.encode(corpus_text, add_special_tokens=False)
    if not ids:
        ids = [10, 11, 12, 13, 14, 15, 16, 17]
    out: list[int] = []
    while len(out) < min_tokens:
        out.extend(ids)
    return out


def _build_haystack_with_injections(
    filler_pool: list[int],
    *,
    offset_seed: int,
    hist_len: int,
    sink_tokens: int,
    window_size: int,
    injections: list[tuple[float, list[int], bool]],  # (depth_frac, span_ids, force_seam_straddle)
    block_size: int = 32,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Assemble exact ``hist_len``-token document with clues strictly inside ``[sink, hist_len - window - 32)``."""
    arch_hi = max(sink_tokens + 64, hist_len - window_size - 48)
    arch_span = max(64, arch_hi - sink_tokens)

    # Sort injections by depth_frac and place without overlaps
    ordered = sorted(enumerate(injections), key=lambda x: x[1][0])
    total_inj = sum(len(x[1][1]) for x in ordered)
    n_fill = max(0, hist_len - total_inj)
    start_off = (offset_seed * 9973) % max(1, len(filler_pool) - n_fill - 1)
    fill = filler_pool[start_off : start_off + n_fill]

    doc: list[int] = []
    placed: dict[int, tuple[int, int]] = {}
    fill_cur = 0
    for orig_idx, (depth, span_ids, straddle) in ordered:
        target_pos = sink_tokens + int(round(depth * arch_span))
        if straddle:
            # Force span start right before a blind block_size boundary (offset % B == B - 6)
            rem = (target_pos - sink_tokens) % block_size
            target_pos += (block_size - 6) - rem
        target_pos = max(len(doc) + 8, min(arch_hi - len(span_ids) - 4, target_pos))
        need_fill = max(0, target_pos - len(doc))
        take = min(need_fill, len(fill) - fill_cur)
        doc.extend(fill[fill_cur : fill_cur + take])
        fill_cur += take
        s0 = len(doc)
        doc.extend(span_ids)
        placed[orig_idx] = (s0, len(doc))

    doc.extend(fill[fill_cur:])
    if len(doc) > hist_len:
        doc = doc[:hist_len]
    elif len(doc) < hist_len:
        doc.extend(filler_pool[: hist_len - len(doc)])
    assert len(doc) == hist_len
    return doc, [placed[i] for i in range(len(injections))]


def build_v12_reasoning_tasks(
    tok: Any,
    corpus_text: str,
    *,
    hist_len: int,
    sink_tokens: int = 4,
    window_size: int = 256,
    block_size: int = 32,
    n_trials: int = 4,
    seed: int = 2028,
    split: str = "dev",
    tasks: tuple[str, ...] = ("niah_single", "vt_multihop_4", "qa_multihop_3", "adv_negation_12", "prose_seam_3hop"),
) -> dict[str, list[dict[str, Any]]]:
    """Construct all 5 strictly disjoint long-context pure-geometry reasoning tasks.

    ``split="dev"`` reproduces the matched v1.2/v1.3 benchmark prompts; ``split="confirmatory"``
    uses completely disjoint entity/variable/city/beacon tables, fresh target slots, and shifted
    corpus offsets for zero-overfit held-out confirmation.
    """
    if split not in ("dev", "confirmatory"):
        raise ValueError(f"Unsupported split={split!r}; expected 'dev' or 'confirmatory'")
    is_conf = split == "confirmatory"
    qa_tbl = _QA_CHAINS_CONF if is_conf else _QA_CHAINS
    vt_tbl = _VT_VAR_SETS_CONF if is_conf else _VT_VAR_SETS
    adv_tbl = _ADV_ENTITIES_CONF if is_conf else _ADV_ENTITIES
    neg_tbl = _NEG_STATUSES_CONF if is_conf else _NEG_STATUSES
    off_salt = 1009 if is_conf else 0

    rng = random.Random(seed + (7919 if is_conf else 0))
    pool = _ensure_filler_pool(tok, corpus_text, max(hist_len * 3, 65536))
    suite: dict[str, list[dict[str, Any]]] = {t: [] for t in tasks}

    for trial in range(n_trials):
        depth_cycle = [0.20, 0.50, 0.80, 0.35, 0.65, 0.15]
        d_main = depth_cycle[trial % len(depth_cycle)]

        # 1. niah_single (Easy 1-hop control with 2 decoy inspection logs -> tests Phase B2 early stopping!)
        if "niah_single" in suite:
            code = str(rng.randint(1000000, 9999999))
            decoy1 = str(rng.randint(1000000, 9999999))
            decoy2 = str(rng.randint(1000000, 9999999))
            while decoy1 == code:
                decoy1 = str(rng.randint(1000000, 9999999))
            while decoy2 in (code, decoy1):
                decoy2 = str(rng.randint(1000000, 9999999))
            log_id = (trial + 51) if is_conf else (trial + 1)
            clue = f"\nThe secret archive passkey for inspection log {log_id} is {code}.\n"
            d_clue1 = f"\nThe vault entry number for harbor sector {log_id + 10} is {decoy1}.\n"
            d_clue2 = f"\nThe beacon transit token for depot station {log_id + 20} is {decoy2}.\n"
            depths_n = [0.20, 0.50, 0.80]
            rng.shuffle(depths_n)
            q_txt = f"\nQuestion: What is the secret archive passkey for inspection log {log_id}? Answer with the number only.\nAnswer:"
            doc_ids, clue_spans = _build_haystack_with_injections(
                pool,
                offset_seed=seed + off_salt + trial * 17 + 1,
                hist_len=hist_len,
                sink_tokens=sink_tokens,
                window_size=window_size,
                block_size=block_size,
                injections=[
                    (depths_n[0], tok.encode(clue, add_special_tokens=False), False),
                    (depths_n[1], tok.encode(d_clue1, add_special_tokens=False), False),
                    (depths_n[2], tok.encode(d_clue2, add_special_tokens=False), False),
                ],
            )
            suite["niah_single"].append(
                {
                    "task": "niah_single",
                    "trial": trial,
                    "doc_ids": doc_ids,
                    "q_ids": tok.encode(q_txt, add_special_tokens=False),
                    "target": code,
                    "clue_spans": clue_spans[:1],
                    "target_clue_idx": 0,
                    "max_new_tokens": 16,
                }
            )

        # 2. vt_multihop_4 (3 PARALLEL complete 4-hop chains -> guessing a random number fails!)
        if "vt_multihop_4" in suite:
            vals3: list[str] = []
            while len(vals3) < 3:
                cand_v = str(rng.randint(1000000, 9999999))
                if cand_v not in vals3:
                    vals3.append(cand_v)
            val = vals3[0]
            all_clauses: list[str] = []
            v4_target = ""
            for ci in range(3):
                v1, v2, v3, v4 = vt_tbl[(trial + ci) % len(vt_tbl)]
                if ci == 0:
                    v4_target = v4
                all_clauses.extend(
                    [
                        f"\nVAR {v1} = {vals3[ci]}.\n",
                        f"\nVAR {v2} = {v1}.\n",
                        f"\nVAR {v3} = {v2}.\n",
                        f"\nVAR {v4} = {v3}.\n",
                    ]
                )
            depths12 = [0.08 + 0.78 * (i / 11.0) for i in range(12)]
            rng.shuffle(depths12)
            injs = [(depths12[i], tok.encode(all_clauses[i], add_special_tokens=False), False) for i in range(12)]
            q_txt = f"\nQuestion: Following the VAR assignments in the text, what is the exact numeric value of {v4_target}? Answer with the number only.\nAnswer:"
            doc_ids, clue_spans = _build_haystack_with_injections(
                pool,
                offset_seed=seed + off_salt + trial * 17 + 2,
                hist_len=hist_len,
                sink_tokens=sink_tokens,
                window_size=window_size,
                block_size=block_size,
                injections=injs,
            )
            suite["vt_multihop_4"].append(
                {
                    "task": "vt_multihop_4",
                    "trial": trial,
                    "doc_ids": doc_ids,
                    "q_ids": tok.encode(q_txt, add_special_tokens=False),
                    "target": val,
                    "clue_spans": clue_spans[:4],  # target chain 0 (all 4 hops required)
                    "target_clue_idx": None,
                    "max_new_tokens": 20,
                }
            )

        # 3. qa_multihop_3 (3 PARALLEL complete 3-hop natural-prose chains -> guessing a random city fails!)
        if "qa_multihop_3" in suite:
            all_sents: list[str] = []
            person_t = ""
            city_t = ""
            for ci in range(3):
                person, collection, facility, city = qa_tbl[(trial + ci) % len(qa_tbl)]
                if ci == 0:
                    person_t = person
                    city_t = city
                all_sents.extend(
                    [
                        f"\nArchival note: {person} curated {collection} during the winter expedition.\n",
                        f"\nRegistry update: {collection} is permanently housed inside {facility}.\n",
                        f"\nGazette entry: {facility} is located in the city of {city}.\n",
                    ]
                )
            depths9 = [0.09 + 0.76 * (i / 8.0) for i in range(9)]
            rng.shuffle(depths9)
            injs = [(depths9[i], tok.encode(all_sents[i], add_special_tokens=False), False) for i in range(9)]
            q_txt = f"\nQuestion: In which city is the collection curated by {person_t} permanently housed? Answer with the city name only.\nAnswer:"
            doc_ids, clue_spans = _build_haystack_with_injections(
                pool,
                offset_seed=seed + off_salt + trial * 17 + 3,
                hist_len=hist_len,
                sink_tokens=sink_tokens,
                window_size=window_size,
                block_size=block_size,
                injections=injs,
            )
            suite["qa_multihop_3"].append(
                {
                    "task": "qa_multihop_3",
                    "trial": trial,
                    "doc_ids": doc_ids,
                    "q_ids": tok.encode(q_txt, add_special_tokens=False),
                    "target": city_t,
                    "clue_spans": clue_spans[:3],  # target chain 0 (all 3 hops required)
                    "target_clue_idx": None,
                    "max_new_tokens": 16,
                }
            )

        # 4. adv_negation_12 (12-record adversarial negation/contradiction -> tests B2 Mirror Delib!)
        if "adv_negation_12" in suite:
            ent = adv_tbl[trial % len(adv_tbl)]
            n_rec = 12
            target_slot = ([3, 7, 8, 5] if is_conf else [2, 6, 9, 4])[trial % 4]
            used_codes: set[str] = set()
            codes: list[str] = []
            while len(codes) < n_rec:
                c = str(rng.randint(10000, 99999))
                if c not in used_codes:
                    used_codes.add(c)
                    codes.append(c)
            target_code = codes[target_slot]
            injs = []
            for ri in range(n_rec):
                depth_r = 0.08 + 0.78 * (ri / float(n_rec - 1))
                if ri == target_slot:
                    rec = f"\nAudit log {ri + 1}: {ent} (status: active) uses calibration code {codes[ri]}.\n"
                else:
                    st_bad = neg_tbl[ri % len(neg_tbl)]
                    rec = f"\nAudit log {ri + 1}: {ent} (status: {st_bad}) used calibration code {codes[ri]}.\n"
                injs.append((depth_r, tok.encode(rec, add_special_tokens=False), False))
            neg_list_str = ", ".join(neg_tbl[:-1]) + f", or {neg_tbl[-1]}"
            q_txt = (
                f"\nQuestion: What is the calibration code of {ent} whose status is active "
                f"(excluding all {neg_list_str} records)? "
                f"Answer with the 5-digit code only.\nAnswer:"
            )
            doc_ids, clue_spans = _build_haystack_with_injections(
                pool,
                offset_seed=seed + off_salt + trial * 17 + 4,
                hist_len=hist_len,
                sink_tokens=sink_tokens,
                window_size=window_size,
                block_size=block_size,
                injections=injs,
            )
            suite["adv_negation_12"].append(
                {
                    "task": "adv_negation_12",
                    "trial": trial,
                    "doc_ids": doc_ids,
                    "q_ids": tok.encode(q_txt, add_special_tokens=False),
                    "target": target_code,
                    "distractor_codes": [c for i, c in enumerate(codes) if i != target_slot],
                    "clue_spans": clue_spans,
                    "target_clue_idx": target_slot,
                    "max_new_tokens": 16,
                }
            )

        # 5. prose_seam_3hop (3 PARALLEL header-free B=32 seam-straddling 3-hop chains -> tests Phase B3 snapping!)
        if "prose_seam_3hop" in suite:
            all_sents_p: list[str] = []
            person_p = ""
            city_p = ""
            for ci in range(3):
                person, collection, facility, city = qa_tbl[(trial + 2 + ci) % len(qa_tbl)]
                if ci == 0:
                    person_p = person
                    city_p = city
                all_sents_p.extend(
                    [
                        f" In passing, {person} curated {collection} before departing.",
                        f" Meanwhile, {collection} is permanently housed inside {facility} today.",
                        f" Historically, {facility} is located in the city of {city} near the harbor.",
                    ]
                )
            depths9_p = [0.10 + 0.75 * (i / 8.0) for i in range(9)]
            rng.shuffle(depths9_p)
            injs = [(depths9_p[i], tok.encode(all_sents_p[i], add_special_tokens=False), True) for i in range(9)]
            q_txt = f"\nQuestion: In which city is the collection curated by {person_p} permanently housed? Answer with the city name only.\nAnswer:"
            doc_ids, clue_spans = _build_haystack_with_injections(
                pool,
                offset_seed=seed + off_salt + trial * 17 + 5,
                hist_len=hist_len,
                sink_tokens=sink_tokens,
                window_size=window_size,
                block_size=block_size,
                injections=injs,
            )
            suite["prose_seam_3hop"].append(
                {
                    "task": "prose_seam_3hop",
                    "trial": trial,
                    "doc_ids": doc_ids,
                    "q_ids": tok.encode(q_txt, add_special_tokens=False),
                    "target": city_p,
                    "clue_spans": clue_spans[:3],
                    "target_clue_idx": None,
                    "max_new_tokens": 16,
                }
            )

    return suite


_ALL_QA_CITIES: frozenset[str] = frozenset(c[3].lower() for c in (_QA_CHAINS + _QA_CHAINS_CONF))


def _exact_match(pred: str, target: str) -> bool:
    """Strict single-candidate first-line matcher (rejects multi-candidate guessing lists & negations)."""
    lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
    if not lines:
        return False
    first_line = lines[0]
    first_low = first_line.lower()
    tgt = target.strip()
    if tgt.isdigit():
        # Extract all numeric tokens on line 0; require exact target match AND zero competing
        # distinct same-length decoy numbers (so "98321 or 72345" fails while "Log 3: 98321" passes!).
        nums = re.findall(r"\d+", first_line)
        if tgt not in nums:
            return False
        same_len_distinct = {n for n in nums if len(n) == len(tgt)}
        if same_len_distinct != {tgt}:
            return False
        if re.search(rf"\b(?:not|except|excluding|neither)\s+{re.escape(tgt)}\b", first_low):
            return False
        return True
    # For prose city/entity answers, require whole-word match on line 0, zero competing cities
    # from the task vocabulary, and no explicit negation immediately preceding the target.
    tgt_low = tgt.lower()
    if re.search(rf"\b{re.escape(tgt_low)}\b", first_low) is None:
        return False
    if re.search(rf"\b(?:not|except|excluding|neither)\s+{re.escape(tgt_low)}\b", first_low):
        return False
    if tgt_low in _ALL_QA_CITIES:
        for other_city in _ALL_QA_CITIES:
            if other_city != tgt_low and re.search(rf"\b{re.escape(other_city)}\b", first_low):
                return False
    return True


def _exact_mcnemar_pvalue(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired (arm_a_correct, arm_b_correct) outcomes."""
    b_wins = sum(1 for a, b in pairs if a and not b)  # arm_a=True, arm_b=False
    c_losses = sum(1 for a, b in pairs if (not a) and b)  # arm_a=False, arm_b=True
    n_disc = b_wins + c_losses
    if n_disc == 0:
        return {"n_pairs": len(pairs), "a_only": 0, "b_only": 0, "p_two_sided": 1.0}
    k = min(b_wins, c_losses)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(2**n_disc)
    return {
        "n_pairs": len(pairs),
        "a_only": b_wins,
        "b_only": c_losses,
        "p_two_sided": round(min(1.0, 2.0 * tail), 6),
    }


def _span_coverage(selected_spans: list[tuple[int, int]], clue_spans: list[tuple[int, int]], target_idx: int | None) -> float:
    req = [clue_spans[target_idx]] if target_idx is not None else list(clue_spans)
    if not req:
        return 1.0
    hits = 0
    for cs, ce in req:
        # Consider covered if at least 75% of the clue tokens fall inside the union of selected_spans
        covered_toks = 0
        for t in range(cs, ce):
            if any(lo <= t < hi for lo, hi in selected_spans):
                covered_toks += 1
        if covered_toks >= max(1, int(math.ceil(0.75 * (ce - cs)))):
            hits += 1
    return float(hits) / float(len(req))


@torch.no_grad()
def _greedy_generate_from_cache(
    model: torch.nn.Module,
    tok: Any,
    past: Any,
    q_ids: list[int],
    *,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, list[int]]:
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
    out = model(input_ids=q_t, past_key_values=past, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    for _ in range(max(0, max_new_tokens - 1)):
        if gen[-1] in eos_ids:
            break
        og = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = og.past_key_values
        nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt[0, 0].item()))
    pre = [t for t in gen if t not in eos_ids]
    text = tok.decode(pre, skip_special_tokens=True) if hasattr(tok, "decode") else ""
    return text, gen


@torch.no_grad()
def _prefill_fold_cache(
    model: torch.nn.Module,
    cache: FoldKVCache,
    doc_ids: list[int],
    *,
    chunk_size: int,
    device: torch.device,
) -> float:
    t0 = time.perf_counter()
    inp = torch.tensor([doc_ids], dtype=torch.long, device=device)
    with cache.bulk_prefill():
        for i in range(0, len(doc_ids), chunk_size):
            model(input_ids=inp[:, i : i + chunk_size], past_key_values=cache, use_cache=True)
    _sync_dev(device)
    return time.perf_counter() - t0


@torch.no_grad()
def _run_window_only_arm(
    model: torch.nn.Module,
    tok: Any,
    doc_ids: list[int],
    q_ids: list[int],
    *,
    sink_tokens: int,
    window_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, list[int]]:
    keep_ids = doc_ids[:sink_tokens] + doc_ids[max(sink_tokens, len(doc_ids) - window_size) :] + q_ids
    out = model(input_ids=torch.tensor([keep_ids], dtype=torch.long, device=device), use_cache=True)
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    for _ in range(max(0, max_new_tokens - 1)):
        if gen[-1] in eos_ids:
            break
        og = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = og.past_key_values
        nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt[0, 0].item()))
    pre = [t for t in gen if t not in eos_ids]
    text = tok.decode(pre, skip_special_tokens=True) if hasattr(tok, "decode") else ""
    return text, gen


@torch.no_grad()
def _run_exact_full_kv_arm(
    model: torch.nn.Module,
    tok: Any,
    doc_ids: list[int],
    q_ids: list[int],
    *,
    chunk_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, list[int], float]:
    _reset_vram(device)
    inp = torch.tensor([doc_ids], dtype=torch.long, device=device)
    past = None
    for i in range(0, len(doc_ids), chunk_size):
        out = model(input_ids=inp[:, i : i + chunk_size], past_key_values=past, use_cache=True)
        past = out.past_key_values
    txt, gen = _greedy_generate_from_cache(model, tok, past, q_ids, max_new_tokens=max_new_tokens, device=device)
    vram = _peak_vram_mib(device)
    del past
    _reset_vram(device)
    return txt, gen, vram


@torch.no_grad()
def _run_yoked_random_desk(
    model: torch.nn.Module,
    tok: Any,
    doc_ids: list[int],
    q_ids: list[int],
    *,
    n_blocks: int,
    n_tot_blocks: int,
    sink_tokens: int,
    block_size: int,
    seam_halo: int,
    max_new_tokens: int,
    seed: int,
    device: torch.device,
) -> tuple[str, list[int], list[tuple[int, int]], int]:
    rng = random.Random(seed)
    k = min(max(1, n_blocks), max(1, n_tot_blocks))
    picks = sorted(rng.sample(range(max(1, n_tot_blocks)), k))
    L_doc = len(doc_ids)
    raw_ivs = [
        (max(sink_tokens, sink_tokens + bi * block_size - seam_halo), min(L_doc, sink_tokens + (bi + 1) * block_size + seam_halo))
        for bi in picks
    ]
    merged: list[tuple[int, int]] = []
    for lo, hi in sorted(raw_ivs):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    sep_ids = tok.encode("\n", add_special_tokens=False)[:1] if hasattr(tok, "encode") else []
    desk = list(doc_ids[:sink_tokens])
    for idx_iv, (lo, hi) in enumerate(merged):
        if idx_iv > 0 and sep_ids:
            desk.extend(sep_ids)
        desk.extend(doc_ids[lo:hi])
    desk.extend(q_ids)
    out = model(input_ids=torch.tensor([desk], dtype=torch.long, device=device), use_cache=True)
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    for _ in range(max(0, max_new_tokens - 1)):
        if gen[-1] in eos_ids:
            break
        og = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = og.past_key_values
        nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt[0, 0].item()))
    pre = [t for t in gen if t not in eos_ids]
    text = tok.decode(pre, skip_special_tokens=True) if hasattr(tok, "decode") else ""
    return text, gen, merged, len(desk)


def main() -> int:
    p = argparse.ArgumentParser(description="Goal B (v1.2) Unified Pure-Geometry Reasoning over FoldKVCache Benchmark")
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--pack-preset", choices=["none", "role", "matched"], default="none")
    p.add_argument("--corpus", default="")
    p.add_argument("--hist-len", type=int, default=16384)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--dense-first-layers", type=int, default=2)
    p.add_argument("--n-trials", type=int, default=4)
    p.add_argument("--seed", type=int, default=2028)
    p.add_argument("--split", choices=["dev", "confirmatory"], default="dev")
    p.add_argument("--max-full-kv-len", type=int, default=32768)
    p.add_argument("--offload-cold", action="store_true")
    p.add_argument("--tasks", default="niah_single,vt_multihop_4,qa_multihop_3,adv_negation_12,prose_seam_3hop")
    p.add_argument("--disable-stage15", action="store_true")
    p.add_argument("--assert-zero-leakage", action="store_true")
    p.add_argument("--dry-run-tiny", action="store_true")
    p.add_argument("--output", default="results/bench_v12_fold_reasoning.json")
    args = p.parse_args()

    t0_all = time.perf_counter()
    if args.dry_run_tiny:
        device = torch.device("cpu")
        dtype = torch.float32
        torch.manual_seed(17)
        cfg_t = Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=512,
        )
        model = Qwen3ForCausalLM(cfg_t).eval()

        class _TinyTok:
            eos_token_id = 2

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text == "\n":
                    return [13]
                return [10 + (ord(c) % 80) for c in text[:32]]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(str(x) for x in ids)

        tok: Any = _TinyTok()
        hist_len = 256
        window_size = 32
        block_size = 16
        chunk_size = 64
        dense_first = 1
        n_trials = 1
        corpus_text = _fallback_filler_text()
        corpus_sha = hashlib.sha256(corpus_text.encode()).hexdigest()
        model_label = "tiny_qwen3_cpu_dry_run"
    else:
        device = _pick_device("auto")
        dtype = torch.float16 if device.type == "cuda" else (torch.bfloat16 if device.type == "mps" else torch.float32)
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        if args.pack_preset == "role":
            pack_model_clr_tq(
                model,
                bits_attn=4,
                bits_attn_o=6,
                bits_ffn_read=4,
                bits_ffn_down=6,
                bits_boundary=8,
                bits_low_kick=None,
                block_size=64,
            )
        elif args.pack_preset == "matched":
            pack_model_clr_tq(
                model,
                bits_attn=4,
                bits_attn_o=4,
                bits_ffn_read=4,
                bits_ffn_down=4,
                bits_boundary=4,
                bits_low_kick=None,
                block_size=128,
            )
        hist_len = int(args.hist_len)
        window_size = int(args.window_size)
        block_size = 32
        chunk_size = int(args.chunk_size)
        dense_first = int(args.dense_first_layers)
        n_trials = int(args.n_trials)
        corpus_text = Path(args.corpus).read_text(errors="ignore") if (args.corpus and Path(args.corpus).exists()) else _fallback_filler_text()
        corpus_sha = hashlib.sha256(corpus_text.encode()).hexdigest()
        model_label = args.model

    task_names = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    print(f"=== Goal B (v1.2) Pure-Geometry Reasoning over FoldKVCache ({model_label}, pack={args.pack_preset}, L={hist_len}) ===", flush=True)

    # 1. Task-disjoint 1-time Pre-RoPE IR radar + Q2/Q3 band discovery (ZERO domain overlap!)
    skip_l = tuple(range(dense_first))
    band_report = discover_fold_radar_layers(model, tok, k_fold_q2=12, k_q2=4, k_q3=6, skip_layers=skip_l, head_agg="top2")
    print(
        f"  [Band Discovery] fold_radar={band_report.fold_q2_layers} q2={band_report.q2_layers} "
        f"(hits={band_report.fold_q2_hits}) q3={band_report.q3_layers} in {band_report.discover_sec:.2f}s",
        flush=True,
    )

    suite = build_v12_reasoning_tasks(
        tok,
        corpus_text,
        hist_len=hist_len,
        sink_tokens=4,
        window_size=window_size,
        block_size=block_size,
        n_trials=n_trials,
        seed=args.seed,
        split=args.split,
        tasks=task_names,
    )

    fold_cfg = FoldKVConfig(
        block_size=block_size,
        sink_tokens=4,
        window_size=window_size,
        k_unfold=16,
        prefill_k_unfold=0,
        cold_bits=3,
        kivi_group_size=64,
        radar_mode="ir_centroid_clean",
        radar_center_bath="unit_centered",
        radar_subblocks=4,
        keep_inactive_radars=False,
        seam_halo=8,
        dense_first_layers=dense_first,
        adaptive_k_max=48,
        adaptive_k_pr_gain=1.5,
        adaptive_k_temp=0.5,
        adaptive_k_calibrate="std",
        adaptive_k_prefill=False,
        rebase_positions=True,
        rebase_sync_heads=True,
        rebase_sync_mode="zscore",
        decode_lock_chart=True,
        decode_lock_steps=16,
        offload_cold_to_cpu=bool(args.offload_cold),
    )

    # Unconfounded 4-step ablation ladder (IDENTICAL seam_halo=4, probe_seam=0, Stage-1.5 & refractory across all 4):
    #   b1_only         : Pure B1 wavefront (zero Q3 calls: enable_deliberation=False, use_clr_desk_distill=False)
    #   b1_b2           : + B2 Mirror Delib (enable_deliberation=True, use_coherence_snap=False, use_clr_desk_distill=False)
    #   b1_b2_b3_noclr  : + B3 Coherence Snap WITHOUT CLR Desk Distillation (chronological order, direct CLR control!)
    #   unified         : Full v1.4 (+ Living CLR Desk Distillation + Wave-Chain Order)
    matched_halo = 4
    use_s15 = not bool(args.disable_stage15)
    eng_b1 = FoldReasoningEngine(
        model,
        tok,
        band_report=band_report,
        config=FoldReasoningConfig(
            max_hops=4,
            use_stage15_token_refine=use_s15,
            enable_deliberation=False,
            use_coherence_snap=False,
            use_clr_desk_distill=False,
            clr_desk_order="chronological",
            probe_seam=0,
            seam_halo=matched_halo,
        ),
    )
    eng_b1_b2 = FoldReasoningEngine(
        model,
        tok,
        band_report=band_report,
        config=FoldReasoningConfig(
            max_hops=4,
            use_stage15_token_refine=use_s15,
            enable_deliberation=True,
            use_coherence_snap=False,
            use_clr_desk_distill=False,
            clr_desk_order="chronological",
            probe_seam=0,
            seam_halo=matched_halo,
        ),
    )
    eng_noclr = FoldReasoningEngine(
        model,
        tok,
        band_report=band_report,
        config=FoldReasoningConfig(
            max_hops=4,
            use_stage15_token_refine=use_s15,
            enable_deliberation=True,
            use_coherence_snap=True,
            use_clr_desk_distill=False,
            clr_desk_order="chronological",
            probe_seam=0,
            seam_halo=matched_halo,
        ),
    )
    eng_unified = FoldReasoningEngine(
        model,
        tok,
        band_report=band_report,
        config=FoldReasoningConfig(
            max_hops=4,
            use_stage15_token_refine=use_s15,
            enable_deliberation=True,
            use_coherence_snap=True,
            use_clr_desk_distill=True,
            clr_desk_order="wave_chain",
            probe_seam=0,
            seam_halo=matched_halo,
        ),
    )

    arm_names = [
        "window_only_k0",
        "exact_full_kv",
        "foldkv_single_pass",
        "yoked_random_desk",
        "fold_reasoning_b1_only",
        "fold_reasoning_b1_b2",
        "fold_reasoning_b1_b2_b3_noclr",
        "fold_reasoning_unified",
    ]
    results_by_task: dict[str, dict[str, Any]] = {}

    for tname in task_names:
        items = suite[tname]
        rows: list[dict[str, Any]] = []
        for item in items:
            doc_ids = item["doc_ids"]
            q_ids = item["q_ids"]
            target = item["target"]
            clue_spans = item["clue_spans"]
            tgt_idx = item["target_clue_idx"]
            max_new = int(item["max_new_tokens"])

            row: dict[str, Any] = {
                "task": tname,
                "trial": item["trial"],
                "hist_len": len(doc_ids),
                "target": target,
                "arms": {},
            }

            # Arm 1: window_only_k0 (strict zero-leakage control)
            w_txt, _ = _run_window_only_arm(
                model, tok, doc_ids, q_ids, sink_tokens=4, window_size=window_size, max_new_tokens=max_new, device=device
            )
            row["arms"]["window_only_k0"] = {"pred": w_txt, "exact": _exact_match(w_txt, target)}

            # Arm 2: exact_full_kv (ceiling when VRAM allows)
            if hist_len <= int(args.max_full_kv_len):
                try:
                    f_txt, _, f_vram = _run_exact_full_kv_arm(
                        model, tok, doc_ids, q_ids, chunk_size=chunk_size, max_new_tokens=max_new, device=device
                    )
                    row["arms"]["exact_full_kv"] = {
                        "pred": f_txt,
                        "exact": _exact_match(f_txt, target),
                        "peak_vram_mib": f_vram,
                    }
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        _reset_vram(device)
                        row["arms"]["exact_full_kv"] = {"pred": "[OOM]", "exact": None, "oom": True}
                    else:
                        raise
            else:
                row["arms"]["exact_full_kv"] = {"pred": "[SKIPPED_OOM_GUARD]", "exact": None, "skipped": True}

            # Shared SINGLE FoldKVCache prefill reused read-only across B1, B1+B2, Unified, Yoked, and finally Single-Pass!
            # Peak VRAM is reset and recorded independently around prefill and EVERY arm cleanly.
            _reset_vram(device)
            cache = FoldKVCache.from_model(model, config=fold_cfg)
            with attach_fold_memory(model, cache):
                prefill_s = _prefill_fold_cache(model, cache, doc_ids, chunk_size=chunk_size, device=device)
                prefill_vram = _peak_vram_mib(device)
                cold_mib = round(cache.memory_stats()["cold_occupied_mib"], 2)
                seq_pre = cache.get_seq_length()
                row["fold_prefill"] = {
                    "prefill_sec": round(prefill_s, 3),
                    "peak_vram_mib": prefill_vram,
                    "cold_occupied_mib": cold_mib,
                }

                # Arm 5: fold_reasoning_b1_only (read-only on cache!)
                _reset_vram(device)
                res_b1 = eng_b1.answer(cache, doc_ids, q_ids, max_new_tokens=max_new)
                _sync_dev(device)
                b1_vram = _peak_vram_mib(device)
                assert cache.get_seq_length() == seq_pre, "FoldReasoningEngine mutated FoldKVCache!"
                row["arms"]["fold_reasoning_b1_only"] = {
                    "pred": res_b1.text,
                    "exact": _exact_match(res_b1.text, target),
                    "coverage": round(_span_coverage(res_b1.selected_spans, clue_spans, tgt_idx), 4),
                    "hops": res_b1.hops_executed,
                    "n_blocks": len(res_b1.selected_blocks),
                    "desk_tokens": res_b1.desk_tokens,
                    "compaction_ratio": res_b1.compaction_ratio,
                    "reason_ms": res_b1.timings_ms.get("total_ms", 0.0),
                    "peak_vram_mib": b1_vram,
                }

                # Arm 6: fold_reasoning_b1_b2 (B1 + B2 Mirror Delib, NO B3 snapping, read-only on cache!)
                _reset_vram(device)
                res_b12 = eng_b1_b2.answer(cache, doc_ids, q_ids, max_new_tokens=max_new)
                _sync_dev(device)
                b12_vram = _peak_vram_mib(device)
                assert cache.get_seq_length() == seq_pre, "FoldReasoningEngine mutated FoldKVCache!"
                row["arms"]["fold_reasoning_b1_b2"] = {
                    "pred": res_b12.text,
                    "exact": _exact_match(res_b12.text, target),
                    "coverage": round(_span_coverage(res_b12.selected_spans, clue_spans, tgt_idx), 4),
                    "hops": res_b12.hops_executed,
                    "n_blocks": len(res_b12.selected_blocks),
                    "delib_triggered": res_b12.deliberation_triggered,
                    "delib_passes": res_b12.deliberation_passes,
                    "delib_margin": res_b12.deliberation_margin,
                    "desk_tokens": res_b12.desk_tokens,
                    "compaction_ratio": res_b12.compaction_ratio,
                    "reason_ms": res_b12.timings_ms.get("total_ms", 0.0),
                    "peak_vram_mib": b12_vram,
                }

                # Arm 6b: fold_reasoning_b1_b2_b3_noclr (B1 + B2 + B3 coherence snap WITHOUT CLR desk distill, direct CLR control!)
                _reset_vram(device)
                res_nc = eng_noclr.answer(cache, doc_ids, q_ids, max_new_tokens=max_new)
                _sync_dev(device)
                nc_vram = _peak_vram_mib(device)
                assert cache.get_seq_length() == seq_pre, "FoldReasoningEngine mutated FoldKVCache!"
                row["arms"]["fold_reasoning_b1_b2_b3_noclr"] = {
                    "pred": res_nc.text,
                    "exact": _exact_match(res_nc.text, target),
                    "coverage": round(_span_coverage(res_nc.selected_spans, clue_spans, tgt_idx), 4),
                    "hops": res_nc.hops_executed,
                    "n_blocks": len(res_nc.selected_blocks),
                    "delib_triggered": res_nc.deliberation_triggered,
                    "delib_passes": res_nc.deliberation_passes,
                    "delib_margin": res_nc.deliberation_margin,
                    "desk_tokens": res_nc.desk_tokens,
                    "compaction_ratio": res_nc.compaction_ratio,
                    "reason_ms": res_nc.timings_ms.get("total_ms", 0.0),
                    "peak_vram_mib": nc_vram,
                }

                # Arm 7: fold_reasoning_unified (B1 + B2 + B3 + Living CLR Desk Distill + Wave-Chain Order, read-only on cache!)
                _reset_vram(device)
                res_u = eng_unified.answer(cache, doc_ids, q_ids, max_new_tokens=max_new)
                _sync_dev(device)
                u_vram = _peak_vram_mib(device)
                assert cache.get_seq_length() == seq_pre, "FoldReasoningEngine mutated FoldKVCache!"
                row["arms"]["fold_reasoning_unified"] = {
                    "pred": res_u.text,
                    "exact": _exact_match(res_u.text, target),
                    "coverage": round(_span_coverage(res_u.selected_spans, clue_spans, tgt_idx), 4),
                    "hops": res_u.hops_executed,
                    "n_blocks": len(res_u.selected_blocks),
                    "clr_pruned_count": len(res_u.clr_pruned_blocks),
                    "clr_distill_ms": res_u.timings_ms.get("clr_distill_ms", 0.0),
                    "delib_triggered": res_u.deliberation_triggered,
                    "delib_passes": res_u.deliberation_passes,
                    "delib_margin": res_u.deliberation_margin,
                    "delib_bracket": res_u.deliberation_escalated_bracket,
                    "wave1_pr": res_u.wave_telemetry[0].pr if res_u.wave_telemetry else 0.0,
                    "wave1_margin": res_u.wave_telemetry[0].margin if res_u.wave_telemetry else 0.0,
                    "wave1_raw_peak": res_u.wave_telemetry[0].raw_peak if res_u.wave_telemetry else 0.0,
                    "desk_tokens": res_u.desk_tokens,
                    "compaction_ratio": res_u.compaction_ratio,
                    "reason_ms": res_u.timings_ms.get("total_ms", 0.0),
                    "peak_vram_mib": u_vram,
                }

                # Arm 4: yoked_random_desk (matched block count & halo causal control, collision-free seed)
                n_tot_blks = max(1, (len(doc_ids) - 4 + block_size - 1) // block_size)
                yoked_seed = int.from_bytes(
                    hashlib.sha256(f"{args.seed}:{tname}:{item['trial']}".encode()).digest()[:8], "little"
                )
                _reset_vram(device)
                with cache.bypass():
                    r_txt, _, r_spans, r_desk_toks = _run_yoked_random_desk(
                        model,
                        tok,
                        doc_ids,
                        q_ids,
                        n_blocks=max(1, len(res_u.selected_blocks)),
                        n_tot_blocks=n_tot_blks,
                        sink_tokens=4,
                        block_size=block_size,
                        seam_halo=matched_halo,
                        max_new_tokens=max_new,
                        seed=yoked_seed,
                        device=device,
                    )
                _sync_dev(device)
                r_vram = _peak_vram_mib(device)
                assert cache.get_seq_length() == seq_pre
                row["arms"]["yoked_random_desk"] = {
                    "pred": r_txt,
                    "exact": _exact_match(r_txt, target),
                    "coverage": round(_span_coverage(r_spans, clue_spans, tgt_idx), 4),
                    "n_blocks": max(1, len(res_u.selected_blocks)),
                    "desk_tokens": r_desk_toks,
                    "peak_vram_mib": r_vram,
                }

                # Arm 3: foldkv_single_pass (mutates cache by appending question + decode, run LAST!)
                _reset_vram(device)
                t_sp0 = time.perf_counter()
                sp_txt, _ = _greedy_generate_from_cache(
                    model, tok, cache, q_ids, max_new_tokens=max_new, device=device
                )
                _sync_dev(device)
                sp_ms = round((time.perf_counter() - t_sp0) * 1000.0, 2)
                sp_vram = _peak_vram_mib(device)
                row["arms"]["foldkv_single_pass"] = {
                    "pred": sp_txt,
                    "exact": _exact_match(sp_txt, target),
                    "prefill_sec": round(prefill_s, 3),
                    "query_decode_ms": sp_ms,
                    "peak_vram_mib": sp_vram,
                    "cold_occupied_mib": cold_mib,
                }

            del cache
            _reset_vram(device)
            rows.append(row)
            print(
                f"  [{tname} t{item['trial']}] target={target!r} | "
                f"win={row['arms']['window_only_k0']['exact']} "
                f"full={row['arms']['exact_full_kv']['exact']} "
                f"sp={row['arms']['foldkv_single_pass']['exact']} "
                f"rand={row['arms']['yoked_random_desk']['exact']} "
                f"b1={row['arms']['fold_reasoning_b1_only']['exact']} (cov={row['arms']['fold_reasoning_b1_only']['coverage']:.2f}) "
                f"b12={row['arms']['fold_reasoning_b1_b2']['exact']} (cov={row['arms']['fold_reasoning_b1_b2']['coverage']:.2f}) "
                f"noclr={row['arms']['fold_reasoning_b1_b2_b3_noclr']['exact']} (cov={row['arms']['fold_reasoning_b1_b2_b3_noclr']['coverage']:.2f}) "
                f"uni={row['arms']['fold_reasoning_unified']['exact']} (cov={row['arms']['fold_reasoning_unified']['coverage']:.2f}, "
                f"hops={row['arms']['fold_reasoning_unified']['hops']}, delib={row['arms']['fold_reasoning_unified']['delib_triggered']})",
                flush=True,
            )

        # Task summary
        summary: dict[str, Any] = {}
        for arm in arm_names:
            vals = [r["arms"][arm]["exact"] for r in rows if r["arms"][arm]["exact"] is not None]
            summary[arm] = {
                "exact_rate": round(sum(1 for v in vals if v) / float(len(vals)), 4) if vals else None,
                "exact_count": sum(1 for v in vals if v),
                "n_valid": len(vals),
            }
            if arm == "exact_full_kv":
                summary[arm]["oom_count"] = sum(1 for r in rows if r["arms"][arm].get("oom"))
            if arm in (
                "fold_reasoning_b1_only",
                "fold_reasoning_b1_b2",
                "fold_reasoning_b1_b2_b3_noclr",
                "fold_reasoning_unified",
                "yoked_random_desk",
            ):
                covs = [r["arms"][arm]["coverage"] for r in rows]
                summary[arm]["mean_coverage"] = round(sum(covs) / float(len(covs)), 4)
                full_chain_hits = sum(
                    1 for r in rows if r["arms"][arm]["exact"] is True and r["arms"][arm]["coverage"] >= 1.0
                )
                summary[arm]["full_chain_exact_rate"] = round(full_chain_hits / float(len(rows)), 4)
                dtoks = [r["arms"][arm]["desk_tokens"] for r in rows if "desk_tokens" in r["arms"][arm]]
                if dtoks:
                    summary[arm]["mean_desk_tokens"] = round(sum(dtoks) / float(len(dtoks)), 1)
                rms = [r["arms"][arm]["reason_ms"] for r in rows if "reason_ms" in r["arms"][arm]]
                if rms:
                    summary[arm]["mean_reason_ms"] = round(sum(rms) / float(len(rms)), 2)
            vrams = [r["arms"][arm].get("peak_vram_mib", 0.0) for r in rows if "peak_vram_mib" in r["arms"][arm]]
            if vrams:
                summary[arm]["max_peak_vram_mib"] = round(max(vrams), 2)
            if arm == "fold_reasoning_unified":
                summary[arm]["mean_hops"] = round(sum(r["arms"][arm]["hops"] for r in rows) / float(len(rows)), 2)
                summary[arm]["delib_rate"] = round(
                    sum(1 for r in rows if r["arms"][arm]["delib_triggered"]) / float(len(rows)), 4
                )
                summary[arm]["mean_delib_passes"] = round(
                    sum(r["arms"][arm]["delib_passes"] for r in rows) / float(len(rows)), 2
                )
                summary[arm]["mean_compaction_ratio"] = round(
                    sum(r["arms"][arm]["compaction_ratio"] for r in rows) / float(len(rows)), 2
                )
        results_by_task[tname] = {"summary": summary, "rows": rows}

    # Macro summary & exact paired McNemar tests across all evaluated trials
    macro: dict[str, float | None] = {}
    for arm in arm_names:
        rates = [
            results_by_task[t]["summary"][arm]["exact_rate"]
            for t in task_names
            if results_by_task[t]["summary"][arm]["exact_rate"] is not None
        ]
        macro[arm] = round(sum(rates) / float(len(rates)), 4) if rates else None

    all_rows = [r for t in task_names for r in results_by_task[t]["rows"]]

    def _pair_arm(arm_a: str, arm_b: str) -> list[tuple[bool, bool]]:
        return [
            (bool(r["arms"][arm_a]["exact"]), bool(r["arms"][arm_b]["exact"]))
            for r in all_rows
            if r["arms"][arm_a]["exact"] is not None and r["arms"][arm_b]["exact"] is not None
        ]

    paired_uni_vs_sp = _pair_arm("fold_reasoning_unified", "foldkv_single_pass")
    paired_uni_vs_full = _pair_arm("fold_reasoning_unified", "exact_full_kv")
    paired_b12_vs_sp = _pair_arm("fold_reasoning_b1_b2", "foldkv_single_pass")
    paired_b12_vs_full = _pair_arm("fold_reasoning_b1_b2", "exact_full_kv")
    paired_b1_vs_sp = _pair_arm("fold_reasoning_b1_only", "foldkv_single_pass")
    paired_b1_vs_full = _pair_arm("fold_reasoning_b1_only", "exact_full_kv")
    paired_uni_vs_b12 = _pair_arm("fold_reasoning_unified", "fold_reasoning_b1_b2")
    paired_uni_vs_noclr = _pair_arm("fold_reasoning_unified", "fold_reasoning_b1_b2_b3_noclr")
    paired_noclr_vs_b12 = _pair_arm("fold_reasoning_b1_b2_b3_noclr", "fold_reasoning_b1_b2")
    paired_b12_vs_b1 = _pair_arm("fold_reasoning_b1_b2", "fold_reasoning_b1_only")
    zero_leak_ok = all(r["arms"]["window_only_k0"]["exact"] is False for r in all_rows)

    payload = {
        "benchmark": "v14_fold_reasoning_goal_b",
        "split": "dev_matched_v12_v13" if args.split == "dev" else "confirmatory_held_out",
        "locked_sha": _git_sha(),
        "model": model_label,
        "pack_preset": args.pack_preset,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "hist_len": hist_len,
        "n_trials": n_trials,
        "seed": args.seed,
        "corpus_sha256": corpus_sha,
        "matched_seam_halo": matched_halo,
        "stage15_token_refine": use_s15,
        "stage15_pair_blend": eng_unified.config.stage15_pair_blend,
        "stage15_bath_trim_frac": eng_unified.config.stage15_bath_trim_frac,
        "stage15_coherence_capital_blend": eng_unified.config.use_stage15_coherence_capital_blend,
        "wave_refractory": eng_unified.config.use_wave_refractory,
        "clr_desk_distill": eng_unified.config.use_clr_desk_distill,
        "clr_desk_order": eng_unified.config.clr_desk_order,
        "max_snap": eng_unified.config.max_snap,
        "snap_z_thresh": eng_unified.config.snap_z_thresh,
        "snap_min_drop": eng_unified.config.snap_min_drop,
        "zero_leakage_floor_passed": zero_leak_ok,
        "band_report": {
            "fold_q2_layers": list(band_report.fold_q2_layers),
            "q2_layers": list(band_report.q2_layers),
            "q3_layers": list(band_report.q3_layers),
            "fold_q2_hits": list(band_report.fold_q2_hits),
            "fold_q2_scores": list(band_report.fold_q2_scores),
            "q3_scores": list(band_report.q3_scores),
            "discover_sec": band_report.discover_sec,
        },
        "macro_exact_rate": macro,
        "paired_tests": {
            "unified_vs_single_pass_mcnemar": _exact_mcnemar_pvalue(paired_uni_vs_sp),
            "unified_vs_exact_full_kv_mcnemar": _exact_mcnemar_pvalue(paired_uni_vs_full) if paired_uni_vs_full else None,
            "b1_b2_vs_single_pass_mcnemar": _exact_mcnemar_pvalue(paired_b12_vs_sp),
            "b1_b2_vs_exact_full_kv_mcnemar": _exact_mcnemar_pvalue(paired_b12_vs_full) if paired_b12_vs_full else None,
            "b1_only_vs_single_pass_mcnemar": _exact_mcnemar_pvalue(paired_b1_vs_sp),
            "b1_only_vs_exact_full_kv_mcnemar": _exact_mcnemar_pvalue(paired_b1_vs_full) if paired_b1_vs_full else None,
            "unified_vs_b1_b2_mcnemar": _exact_mcnemar_pvalue(paired_uni_vs_b12),
            "unified_vs_noclr_mcnemar": _exact_mcnemar_pvalue(paired_uni_vs_noclr),
            "noclr_vs_b1_b2_mcnemar": _exact_mcnemar_pvalue(paired_noclr_vs_b12),
            "b1_b2_vs_b1_only_mcnemar": _exact_mcnemar_pvalue(paired_b12_vs_b1),
        },
        "by_task": results_by_task,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }

    print("\n=== MACRO SUMMARY ===", json.dumps(macro, indent=2), flush=True)
    if not args.dry_run_tiny:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"Saved receipt to {out_p}", flush=True)
    if args.assert_zero_leakage and not zero_leak_ok:
        print("ERROR: Zero-leakage floor failed (window_only_k0 scored > 0)!", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
