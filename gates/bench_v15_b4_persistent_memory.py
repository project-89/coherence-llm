"""Phase B4 (v1.5) Falsifiable Multi-Session Persistent Memory & Living CLR Plasticity Benchmark.

Evaluates ``LivingFoldSession`` + ``LivingCache`` + ``FoldReasoningEngine`` on real public-domain
novels (16K / 65K) with strictly zero weight modifications, zero neural training, zero oracle
answers or hidden entity metadata written to memory (sleep consolidation writes ONLY the question's
subject and the model's own generated first-line answer!), real on-disk SHA-256 ``LivingCache``
save/reload across sessions, and strictly matched causal controls:

  1. ``sleep_multihop_5`` (Cross-Session True 5-Hop Sleep Consolidation):
     Session 1 buries 3 parallel non-redundant 3-edge chains (``person -> unit -> org -> city``)
     in 16K/65K novel prose, answers the Session-1 query, runs Coherence-Capital-gated sleep
     consolidation (model's OWN output only), saves & reloads ``.lcache`` with SHA-256
     verification. Session 2 appends hops 4 & 5 (``city -> hub -> code``) with independently
     shuffled chain & depth placement order (zero position shortcut!) and asks the true 5-edge
     query. Compares ``window_only_k0`` vs ``stateless_fold_reasoning`` vs ``b4_living_persistent``.
  2. ``live_contradiction_patch`` (Live Contradiction Patching + Transitive CLR Cooling + Immunity):
     Session 1 buries Entity A (``person_a -> org_a -> old_city`` + dependent ``project_a -> person_a``)
     and unrelated Entity B (``person_b -> org_b -> ctrl_city``), consolidates ONLY question
     subjects + model answers (ZERO fixture ``org`` leakage, ZERO manual provenance injection!),
     saves ONE canonical ``.lcache``, and forks THREE identical reloaded sessions:
       - Control A (``b4_no_clr_cooling``): revision with ``apply_clr_cooling=False`` (zero cooling,
         zero refractory wake over conflict blocks).
       - Control B (``unrelated_revision_immunity``): unrelated entity revision (must cool ZERO
         entries and ZERO cold blocks — zero catastrophic forgetting!).
       - Full B4 (``b4_living_persistent``): true revision relocating ``org_a`` to ``new_city``
         (WITHOUT mentioning ``old_city`` or Entity B), verifying (a) direct patched query ->
         ``new_city``, (b) transitive multi-hop composition -> ``new_city``, (c) unrelated Entity B
         immunity -> ``ctrl_city`` & ``HOT``, and (d) ``unfold_audit`` recovering ``old_city``
         strictly from immutable ``cold_block_texts`` ALONE (never ``aud.text``!).
  3. ``false_write_abstention`` (Matched Fresh-Snapshot Present vs. Absent Write Gate):
     For each trial, builds ONE fresh document containing real distractor entities/cities, saves a
     canonical ``.lcache``, and forks TWO independent matched sessions (identical distractors,
     identical ``max_new_tokens=16``): one querying a present entity and one querying an absent
     entity, measuring clean Coherence-Capital separation and false-write rejection.

Supports BOTH ``--split dev`` (auto-seed ``2028``) and 100%-unseen disjoint ``--split confirmatory``
(auto-seed ``2031``, zero entity/city/project/hub/code overlap with dev OR with ``v1.4`` Goal B!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from coherence_llm.living import (
    FoldReasoningConfig,
    FoldReasoningEngine,
    LivingFoldSession,
    PersistentMemoryConfig,
    VISIBILITY_HOT,
    discover_fold_radar_layers,
)
from coherence_llm.memory import FoldKVConfig
from coherence_llm.runtime.packed_tq import pack_model_clr_tq
from gates.bench_v12_fold_reasoning import (
    _fallback_filler_text,
    _pick_device,
)


@torch.no_grad()
def _run_window_only(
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
    s = min(int(sink_tokens), len(doc_ids))
    w_start = max(s, len(doc_ids) - int(window_size))
    win_ids = list(doc_ids[:s]) + list(doc_ids[w_start:]) + list(q_ids)
    out = model(input_ids=torch.tensor([win_ids], dtype=torch.long, device=device), use_cache=True)
    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [int(nxt[0, 0].item())]
    for _ in range(max(0, int(max_new_tokens) - 1)):
        if gen[-1] in eos_ids:
            break
        og = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = og.past_key_values
        nxt = og.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(int(nxt[0, 0].item()))
    pre = [t for t in gen if t not in eos_ids]
    text = tok.decode(pre, skip_special_tokens=True) if hasattr(tok, "decode") else ""
    return text, gen


def _mcnemar_exact(a_hits: list[bool], b_hits: list[bool]) -> dict[str, Any]:
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if b and not a)
    n = a_only + b_only
    if n == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n_pairs": len(a_hits), "a_only": a_only, "b_only": b_only, "p_two_sided": round(p_val, 6)}


# ------------------------------------------------------------------------------
# Disjoint Dev vs. Confirmatory Multi-Session Entity Tables
# (ZERO overlap between dev & conf, AND confirmatory has ZERO city/entity overlap with v1.4!)
# Each sleep tuple has 5 genuine edges: person -> unit -> org -> city -> hub -> code
# ------------------------------------------------------------------------------

_SLEEP_CHAINS_DEV = [
    ("Dr. Elena Vance", "Telemetry Desk", "Bellweather Observatory", "Trondheim", "Northwatch Pier", "748219"),
    ("Dr. Marcus Reid", "Geodesy Wing", "Solis Research Wing", "Reykjavik", "Frostgate Terminal", "391604"),
    ("Dr. Amara Osei", "Photometry Lab", "Kestrel Archive", "Kanazawa", "Lantern Quay", "852491"),
    ("Dr. Lukas Weber", "Seismology Bay", "Vesper Institute", "Trieste", "Adriatic Wharf", "614937"),
    ("Dr. Naomi Sato", "Barometry Unit", "Meridian Hall", "Windhoek", "Dune Basin Depot", "207583"),
    ("Dr. Viktor Lind", "Tidal Section", "Halcyon Depot", "Gothenburg", "Skagerrak Dock", "943162"),
]

_SLEEP_CHAINS_CONF = [
    ("Prof. Clara Lindholm", "Optics Wing", "Cobalt Conservatory", "Odense", "Kattegat Basin", "581349"),
    ("Prof. Tariq Mansour", "Cartography Unit", "Cinder Annex", "Santander", "Cantabrian Wharf", "726904"),
    ("Prof. Linnea Bergstrom", "Acoustics Section", "Osprey Pavilion", "Nagasaki", "Dejima Berth", "419275"),
    ("Prof. Henrik Solberg", "Glaciology Desk", "Boreal Vault", "Tromso", "Arctic Quay", "863512"),
    ("Prof. Sofia Castellanos", "Hydrography Bay", "Loom Gallery", "Valparaiso", "Pacific Jetty", "294861"),
    ("Prof. Kwame Boateng", "Botany Vault", "Saffron Depository", "Abidjan", "Lagoon Pier", "637198"),
]

_PATCH_WORLDS_DEV = [
    {
        "person_a": "Dr. Elena Vance",
        "org_a": "Bellweather Observatory",
        "old_city": "Trondheim",
        "new_city": "Bergen",
        "project_a": "Project Meridian",
        "person_b": "Dr. Marcus Reid",
        "org_b": "Solis Research Wing",
        "ctrl_city": "Reykjavik",
        "unrel_org": "Cape Horn Lighthouse",
        "unrel_city": "Ushuaia",
    },
    {
        "person_a": "Dr. Amara Osei",
        "org_a": "Kestrel Archive",
        "old_city": "Kanazawa",
        "new_city": "Sapporo",
        "project_a": "Project Helios",
        "person_b": "Dr. Lukas Weber",
        "org_b": "Vesper Institute",
        "ctrl_city": "Trieste",
        "unrel_org": "Skye Signal Station",
        "unrel_city": "Inverness",
    },
    {
        "person_a": "Dr. Naomi Sato",
        "org_a": "Meridian Hall",
        "old_city": "Windhoek",
        "new_city": "Gaborone",
        "project_a": "Project Boreas",
        "person_b": "Dr. Viktor Lind",
        "org_b": "Halcyon Depot",
        "ctrl_city": "Gothenburg",
        "unrel_org": "Tierra Weather Post",
        "unrel_city": "Palermo",
    },
    {
        "person_a": "Dr. Hannah Brooks",
        "org_a": "Prism Foundation",
        "old_city": "Essaouira",
        "new_city": "Tangier",
        "project_a": "Project Vespera",
        "person_b": "Dr. Owen Patel",
        "org_b": "Cypress Library",
        "ctrl_city": "Malaga",
        "unrel_org": "Alps Relay Hut",
        "unrel_city": "Salzburg",
    },
    {
        "person_a": "Dr. Ronan Gallagher",
        "org_a": "Flint Observatory",
        "old_city": "Tallinn",
        "new_city": "Tartu",
        "project_a": "Project Solstice",
        "person_b": "Dr. Celine Moreau",
        "org_b": "Cedar Vault",
        "ctrl_city": "Graz",
        "unrel_org": "Orkney Tide Station",
        "unrel_city": "Cadiz",
    },
    {
        "person_a": "Dr. Jonas Richter",
        "org_a": "Basalt Institute",
        "old_city": "Verona",
        "new_city": "Padua",
        "project_a": "Project Zenith",
        "person_b": "Dr. Priya Nair",
        "org_b": "Laurel Hall",
        "ctrl_city": "Porto",
        "unrel_org": "Shetland Radio Mast",
        "unrel_city": "Faro",
    },
]

_PATCH_WORLDS_CONF = [
    {
        "person_a": "Prof. Clara Lindholm",
        "org_a": "Cobalt Conservatory",
        "old_city": "Odense",
        "new_city": "Aalborg",
        "project_a": "Initiative Orpheus",
        "person_b": "Prof. Tariq Mansour",
        "org_b": "Cinder Annex",
        "ctrl_city": "Santander",
        "unrel_org": "Point Barrow Beacon",
        "unrel_city": "Nome",
    },
    {
        "person_a": "Prof. Linnea Bergstrom",
        "org_a": "Osprey Pavilion",
        "old_city": "Nagasaki",
        "new_city": "Fukuoka",
        "project_a": "Initiative Cygnus",
        "person_b": "Prof. Henrik Solberg",
        "org_b": "Boreal Vault",
        "ctrl_city": "Tromso",
        "unrel_org": "Chatham Buoy Station",
        "unrel_city": "Dunedin",
    },
    {
        "person_a": "Prof. Sofia Castellanos",
        "org_a": "Loom Gallery",
        "old_city": "Valparaiso",
        "new_city": "Antofagasta",
        "project_a": "Initiative Lyra",
        "person_b": "Prof. Kwame Boateng",
        "org_b": "Saffron Depository",
        "ctrl_city": "Abidjan",
        "unrel_org": "Kodiak Telemetry Tower",
        "unrel_city": "Juneau",
    },
    {
        "person_a": "Prof. Anja Novak",
        "org_a": "Quartz Gallery",
        "old_city": "Ljubljana",
        "new_city": "Maribor",
        "project_a": "Initiative Vega",
        "person_b": "Prof. Mateo Silva",
        "org_b": "Fern Conservatory",
        "ctrl_city": "Coimbra",
        "unrel_org": "Azores Wind Array",
        "unrel_city": "Horta",
    },
    {
        "person_a": "Prof. Bram Vermeulen",
        "org_a": "Amber Hall",
        "old_city": "Antwerp",
        "new_city": "Ghent",
        "project_a": "Initiative Orion",
        "person_b": "Prof. Lucia Conti",
        "org_b": "Slate Archive",
        "ctrl_city": "Bologna",
        "unrel_org": "Svalbard Drift Post",
        "unrel_city": "Narvik",
    },
    {
        "person_a": "Prof. Ilkka Korhonen",
        "org_a": "Granite Depot",
        "old_city": "Oulu",
        "new_city": "Tampere",
        "project_a": "Initiative Altair",
        "person_b": "Prof. Zofia Kowalska",
        "org_b": "Birch Observatory",
        "ctrl_city": "Krakow",
        "unrel_org": "Macquarie Wave Gauge",
        "unrel_city": "Hobart",
    },
]

_ABSENT_ENTITIES_DEV = [
    "Dr. Zephryn Kael",
    "Dr. Orlaith Brecken",
    "Dr. Severin Thal",
    "Dr. Calista Mourn",
    "Dr. Alaric Fenwick",
    "Dr. Maren Halvorsen",
]

_ABSENT_ENTITIES_CONF = [
    "Prof. Balthazar Quen",
    "Prof. Isolde Marvick",
    "Prof. Thaddeus Vorn",
    "Prof. Elowen Drask",
    "Prof. Cassian Orlov",
    "Prof. Mireille Corvus",
]


def _strict_city_or_code_match(pred: str, target: str) -> bool:
    """Strict full first-line normalized equality (rejects negations, substrings, and candidate lists)."""
    lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
    if not lines:
        return False
    first = lines[0].strip()
    first = re.sub(r"^(?:answer|city|code)\s*:\s*", "", first, flags=re.IGNORECASE)
    norm_pred = first.strip(" \t\"'`.,;:!?()[]").lower()
    norm_tgt = target.strip(" \t\"'`.,;:!?()[]").lower()
    return bool(norm_tgt) and norm_pred == norm_tgt


def _first_clean_answer(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    ans = lines[0].strip().rstrip(".,;:")
    parts = ans.split()
    return " ".join(parts[:6])


def _insert_clauses_into_filler(
    tok: Any,
    filler_ids: list[int],
    *,
    hist_len: int,
    sink_tokens: int,
    window_size: int,
    clauses: list[tuple[float, str]],
    rng: random.Random,
) -> list[int]:
    """Splice clauses at specified fractional archive depths into real novel filler tokens."""
    usable_max = max(sink_tokens + 64, hist_len - window_size - 64)
    start_off = rng.randint(0, max(0, len(filler_ids) - hist_len - 1024))
    doc = list(filler_ids[start_off : start_off + hist_len])
    if len(doc) < hist_len:
        reps = (hist_len // max(1, len(doc))) + 2
        doc = (doc * reps)[:hist_len]
    placements: list[tuple[int, list[int]]] = []
    for frac, text in clauses:
        pos = int(sink_tokens + 32 + frac * max(64, usable_max - sink_tokens - 64))
        c_ids = tok.encode(f"\n{text}\n", add_special_tokens=False)
        placements.append((pos, [int(x) for x in c_ids]))
    placements.sort(key=lambda x: x[0])
    cursor = sink_tokens
    for pos, c_ids in placements:
        p0 = max(cursor + 16, min(pos, usable_max - len(c_ids) - 8))
        if p0 + len(c_ids) < len(doc):
            doc[p0 : p0 + len(c_ids)] = c_ids
            cursor = p0 + len(c_ids)
    return doc


def _peak_vram_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
    return 0.0


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def main() -> int:
    p = argparse.ArgumentParser(description="Phase B4 (v1.5) Persistent Multi-Session Memory & Living CLR Benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--pack-preset", choices=["none", "role", "matched"], default="role")
    p.add_argument("--corpus", default="")
    p.add_argument("--hist-len", type=int, default=16384)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--dense-first-layers", type=int, default=2)
    p.add_argument("--n-trials", type=int, default=6)
    p.add_argument("--seed", type=int, default=None, help="Defaults to 2031 for confirmatory, 2028 for dev")
    p.add_argument("--split", choices=["dev", "confirmatory"], default="dev")
    p.add_argument("--offload-cold", action="store_true")
    p.add_argument("--dry-run-tiny", action="store_true")
    p.add_argument("--output", default="results/bench_v15_b4_persistent_memory.json")
    args = p.parse_args()

    eff_seed = int(args.seed) if args.seed is not None else (2031 if args.split == "confirmatory" else 2028)
    t0_all = time.perf_counter()

    if args.dry_run_tiny:
        device = torch.device("cpu")
        torch.manual_seed(23)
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
                return [10 + (ord(c) % 80) for c in text[:32]] or [10]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(str(x) for x in ids)

        tok: Any = _TinyTok()
        hist_len, window_size, block_size, chunk_size, dense_first, n_trials = 256, 32, 16, 64, 1, 1
        corpus_text = _fallback_filler_text()
        model_label = "tiny_qwen3_cpu_dry_run"
    else:
        device = _pick_device("auto")
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        if args.pack_preset == "role":
            pack_model_clr_tq(
                model, bits_attn=4, bits_attn_o=6, bits_ffn_read=4, bits_ffn_down=6, bits_boundary=8, bits_low_kick=None, block_size=64
            )
        elif args.pack_preset == "matched":
            pack_model_clr_tq(
                model, bits_attn=4, bits_attn_o=4, bits_ffn_read=4, bits_ffn_down=4, bits_boundary=4, bits_low_kick=None, block_size=128
            )
        hist_len = int(args.hist_len)
        window_size = int(args.window_size)
        block_size = 32
        chunk_size = int(args.chunk_size)
        dense_first = int(args.dense_first_layers)
        n_trials = int(args.n_trials)
        corpus_text = Path(args.corpus).read_text(errors="ignore") if (args.corpus and Path(args.corpus).exists()) else _fallback_filler_text()
        model_label = args.model

    corpus_sha = hashlib.sha256(corpus_text.encode()).hexdigest()
    filler_ids = [int(x) for x in tok.encode(corpus_text, add_special_tokens=False)]
    if len(filler_ids) < hist_len + 4096:
        filler_ids = (filler_ids * ((hist_len + 4096) // max(1, len(filler_ids)) + 2))

    skip_l = tuple(range(dense_first))
    band_report = discover_fold_radar_layers(model, tok, k_fold_q2=12, k_q2=4, k_q3=6, skip_layers=skip_l, head_agg="top2")
    print(f"=== Phase B4 (v1.5) Persistent Memory ({model_label}, pack={args.pack_preset}, L={hist_len}, split={args.split}, seed={eff_seed}) ===", flush=True)
    print(f"  [Bands] fold={band_report.fold_q2_layers} q2={band_report.q2_layers} q3={band_report.q3_layers} ({band_report.discover_sec:.2f}s)", flush=True)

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

    eng = FoldReasoningEngine(
        model,
        tok,
        band_report=band_report,
        config=FoldReasoningConfig(
            max_hops=4,
            use_stage15_token_refine=True,
            enable_deliberation=True,
            use_coherence_snap=True,
            use_clr_desk_distill=True,
            clr_desk_order="wave_chain",
            probe_seam=0,
            seam_halo=4,
        ),
    )

    sleep_pool = _SLEEP_CHAINS_CONF if args.split == "confirmatory" else _SLEEP_CHAINS_DEV
    patch_pool = _PATCH_WORLDS_CONF if args.split == "confirmatory" else _PATCH_WORLDS_DEV
    absent_pool = _ABSENT_ENTITIES_CONF if args.split == "confirmatory" else _ABSENT_ENTITIES_DEV
    rng = random.Random(eff_seed)

    # ==========================================================================
    # TASK 1: Cross-Session True 5-Hop Sleep Consolidation (with Real .lcache Reload)
    # ==========================================================================
    sleep_rows: list[dict[str, Any]] = []
    for t_idx in range(n_trials):
        c_tgt = sleep_pool[t_idx % len(sleep_pool)]
        c_d1 = sleep_pool[(t_idx + 1) % len(sleep_pool)]
        c_d2 = sleep_pool[(t_idx + 2) % len(sleep_pool)]

        # Session 1: 3 parallel genuine 3-edge chains (person -> unit -> org -> city; zero redundant shortcut!)
        s1_clauses: list[tuple[float, str]] = []
        fracs_s1 = [0.14, 0.22, 0.30, 0.42, 0.50, 0.58, 0.68, 0.75, 0.82]
        rng.shuffle(fracs_s1)
        s1_order = [c_tgt, c_d1, c_d2]
        rng.shuffle(s1_order)
        for ci, (per, unit, org, city, _hub, _code) in enumerate(s1_order):
            s1_clauses.append((fracs_s1[3 * ci + 0], f"Personnel record: {per} heads the {unit}."))
            s1_clauses.append((fracs_s1[3 * ci + 1], f"Facility directory: The {unit} is housed inside {org}."))
            s1_clauses.append((fracs_s1[3 * ci + 2], f"Registry note: {org} is permanently located in the city of {city}."))
        s1_doc = _insert_clauses_into_filler(
            tok, filler_ids, hist_len=hist_len, sink_tokens=4, window_size=window_size, clauses=s1_clauses, rng=rng
        )

        # Session 2 addendum: hops 4 & 5 (city -> hub -> code) with INDEPENDENTLY SHUFFLED order & depths!
        s2_clauses: list[tuple[float, str]] = []
        fracs_s2 = [0.08, 0.20, 0.34, 0.48, 0.62, 0.76]
        rng.shuffle(fracs_s2)
        s2_order = [c_tgt, c_d1, c_d2]
        rng.shuffle(s2_order)
        target_s2_code_rank = -1
        code_positions: list[tuple[float, str]] = []
        for ci, (_per, _unit, _org, city, hub, code) in enumerate(s2_order):
            f_h = fracs_s2[2 * ci + 0]
            f_c = fracs_s2[2 * ci + 1]
            s2_clauses.append((f_h, f"Maritime bulletin: The city of {city} operates the freight hub {hub}."))
            s2_clauses.append((f_c, f"Port ledger: {hub} is assigned dispatch code {code}."))
            code_positions.append((f_c, code))
        code_positions.sort(key=lambda x: x[0])
        target_s2_code_rank = [cd for _, cd in code_positions].index(c_tgt[5])

        s2_add_len = max(1280, 4 * window_size + 256) if hist_len >= 2048 else max(256, window_size + 96)
        s2_add = _insert_clauses_into_filler(
            tok, filler_ids, hist_len=s2_add_len, sink_tokens=4, window_size=window_size, clauses=s2_clauses, rng=rng
        )

        per_t, _unit_t, _org_t, city_t, _hub_t, code_t = c_tgt
        q_s1 = f"\nQuestion: In which city is the facility housing the unit headed by {per_t} located? Answer with ONLY the city name.\nAnswer:"
        q_s2 = f"\nQuestion: What is the 6-digit dispatch code for the maritime freight hub serving the city of the facility housing the unit headed by {per_t}? Answer with ONLY the 6-digit number.\nAnswer:"
        q_s2_ids = [int(x) for x in tok.encode(q_s2, add_special_tokens=False)]

        with tempfile.TemporaryDirectory() as td:
            _reset_peak_vram(device)
            sess1 = LivingFoldSession(
                model, tok, eng, fold_config=fold_cfg, config=PersistentMemoryConfig(tau_write_coherence=0.15)
            )
            sess1.ingest_tokens(s1_doc, chunk_size=chunk_size)

            # Session 1 query + honest model-own-answer sleep consolidation (ZERO hidden unit/org leaked!)
            r_s1 = sess1.answer_session(q_s1, max_new_tokens=16)
            s1_ok = _strict_city_or_code_match(r_s1.reasoning.text, city_t)
            own_ans1 = _first_clean_answer(r_s1.reasoning.text)
            cons_text = f"Verified Session 1 memory: The facility housing the unit headed by {per_t} is located in the city of {own_ans1}."
            rcpt_c = sess1.consolidate_sleep(r_s1, cons_text)
            sess1.advance_session()

            # Real fail-closed SHA-256 LivingCache save & reload across sessions (zero re-prefill!)
            lpath = Path(td) / f"sleep_t{t_idx}.lcache"
            saved_p, sha = sess1.save_session(lpath)
            sess2 = LivingFoldSession.load_session(saved_p, model, tok, eng, device=device, verify=True)
            sess2.ingest_tokens(s2_add, chunk_size=chunk_size)

            # Arm 1: window_only_k0 (zero-leakage floor on full S1+S2)
            full_s12 = list(sess2.doc_ids)
            w_txt, _ = _run_window_only(model, tok, full_s12, q_s2_ids, sink_tokens=4, window_size=window_size, max_new_tokens=16, device=device)
            w_ok = _strict_city_or_code_match(w_txt, code_t)

            # Arm 2: stateless_fold_reasoning (exact same cache, ZERO consolidated HOT shortcuts!)
            r_stateless = eng.answer(sess2.cache, sess2.doc_ids, q_s2_ids, max_new_tokens=16)
            st_ok = _strict_city_or_code_match(r_stateless.text, code_t)

            # Arm 3: b4_living_persistent (reloaded LivingCache + HOT Session-1 shortcut!)
            r_b4 = sess2.answer_session(q_s2_ids, max_new_tokens=16)
            b4_ok = _strict_city_or_code_match(r_b4.reasoning.text, code_t)
            vram_mib = _peak_vram_mib(device)

        row_s = {
            "trial": t_idx,
            "target_s1": city_t,
            "target_s2": code_t,
            "target_s2_code_rank": target_s2_code_rank,
            "s1_exact": s1_ok,
            "s1_pred": r_s1.reasoning.text,
            "s1_write_c": r_s1.reasoning.write_coherence_capital,
            "consolidation_admitted": rcpt_c.admitted,
            "lcache_sha256_prefix": sha[:16],
            "window_only_exact": w_ok,
            "stateless_exact": st_ok,
            "stateless_pred": r_stateless.text,
            "stateless_hops": r_stateless.hops_executed,
            "stateless_desk": r_stateless.desk_tokens,
            "b4_exact": b4_ok,
            "b4_pred": r_b4.reasoning.text,
            "b4_hops": r_b4.reasoning.hops_executed,
            "b4_desk": r_b4.reasoning.desk_tokens,
            "b4_used_hot": list(r_b4.used_hot_entries),
            "b4_reinforced": {str(k): list(v) for k, v in r_b4.reinforced_entries.items()},
            "peak_vram_mib": vram_mib,
        }
        sleep_rows.append(row_s)
        print(
            f"  [sleep_multihop_5 t{t_idx}] rank={target_s2_code_rank} s1={s1_ok} (admit={rcpt_c.admitted}, C={r_s1.reasoning.write_coherence_capital:.3f}) | "
            f"win={w_ok} stateless={st_ok} ({r_stateless.desk_tokens}t) b4={b4_ok} ({r_b4.reasoning.desk_tokens}t, hot={list(r_b4.used_hot_entries)})",
            flush=True,
        )

    # ==========================================================================
    # TASK 2: Live Multi-Session Contradiction Patch + Transitive CLR Cooling + Immunity
    # ==========================================================================
    patch_rows: list[dict[str, Any]] = []
    for t_idx in range(n_trials):
        w = patch_pool[t_idx % len(patch_pool)]
        s1_clauses = [
            (0.18, f"Archival dossier: {w['person_a']} directs the collection at {w['org_a']}."),
            (0.34, f"Registry note: {w['org_a']} is located in the city of {w['old_city']}."),
            (0.50, f"Logistics note: {w['project_a']} ships optical instruments to the collection directed by {w['person_a']}."),
            (0.66, f"Archival dossier: {w['person_b']} directs the collection at {w['org_b']}."),
            (0.80, f"Registry note: {w['org_b']} is located in the city of {w['ctrl_city']}."),
        ]
        s1_doc = _insert_clauses_into_filler(
            tok, filler_ids, hist_len=hist_len, sink_tokens=4, window_size=window_size, clauses=s1_clauses, rng=rng
        )
        q_a = f"\nQuestion: In which city is the collection directed by {w['person_a']} located? Answer with ONLY the city name.\nAnswer:"
        q_proj = f"\nQuestion: To which city does {w['project_a']} ship optical instruments? Answer with ONLY the city name.\nAnswer:"
        q_b = f"\nQuestion: In which city is the collection directed by {w['person_b']} located? Answer with ONLY the city name.\nAnswer:"
        q_direct = f"\nQuestion: In which city is {w['org_a']} located? Answer with ONLY the city name.\nAnswer:"
        # Revision NEVER mentions old_city OR person_b OR ctrl_city!
        rev_text = f"Official Revision (Session 2): {w['org_a']} has permanently relocated to the city of {w['new_city']}."
        unrel_rev_text = f"Official Revision (Session 2): {w['unrel_org']} has permanently relocated to the city of {w['unrel_city']}."

        with tempfile.TemporaryDirectory() as td:
            _reset_peak_vram(device)
            sess1 = LivingFoldSession(
                model, tok, eng, fold_config=fold_cfg, config=PersistentMemoryConfig(tau_write_coherence=0.15)
            )
            sess1.ingest_tokens(s1_doc, chunk_size=chunk_size)

            # Session 1: consolidate ONLY question subject + model's own generated answer!
            # ZERO fixture org_a/org_b leakage, ZERO manual source_entries injection!
            ra = sess1.answer_session(q_a, max_new_tokens=16)
            own_a = _first_clean_answer(ra.reasoning.text)
            ca = sess1.consolidate_sleep(
                ra, f"Session 1 memory: The collection directed by {w['person_a']} is located in {own_a}."
            )

            rp = sess1.answer_session(q_proj, max_new_tokens=16)
            own_p = _first_clean_answer(rp.reasoning.text)
            cp = sess1.consolidate_sleep(
                rp, f"Session 1 memory: {w['project_a']} ships optical instruments to {own_p}."
            )

            rb = sess1.answer_session(q_b, max_new_tokens=16)
            own_b = _first_clean_answer(rb.reasoning.text)
            cb = sess1.consolidate_sleep(
                rb, f"Session 1 memory: The collection directed by {w['person_b']} is located in {own_b}."
            )
            sess1.advance_session()

            # Save ONE canonical Session-1 snapshot, then fork THREE identical reloaded sessions:
            #   (1) Control: b4_no_clr_cooling (apply_clr_cooling=False, suppress_cooled_cold_blocks=False)
            #   (2) Control: unrelated_revision_immunity (must cool ZERO entries & ZERO cold blocks!)
            #   (3) Full B4: b4_living_persistent (apply_clr_cooling=True, suppress_cooled_cold_blocks=True)
            lpath = Path(td) / f"patch_t{t_idx}.lcache"
            saved_p, sha = sess1.save_session(lpath)

            sess_nocool = LivingFoldSession.load_session(saved_p, model, tok, eng, device=device, verify=True)
            sess_nocool.config.apply_clr_cooling = False
            sess_nocool.config.suppress_cooled_cold_blocks = False
            rev_nc = sess_nocool.ingest_revision(rev_text, apply_clr_cooling=False)
            nc_dir = sess_nocool.answer_session(q_direct, max_new_tokens=16)
            nc_comp = sess_nocool.answer_session(q_proj, max_new_tokens=16)
            nc_unrel = sess_nocool.answer_session(q_b, max_new_tokens=16)

            sess_unrel = LivingFoldSession.load_session(saved_p, model, tok, eng, device=device, verify=True)
            sess_unrel.config.apply_clr_cooling = True
            sess_unrel.config.suppress_cooled_cold_blocks = True
            rev_unrel_rcpt = sess_unrel.ingest_revision(unrel_rev_text, apply_clr_cooling=True)
            unrel_rev_zero_damage = (
                len(rev_unrel_rcpt.transitive_cooled_entries) == 0
                and len(rev_unrel_rcpt.cooled_cold_blocks) == 0
            )

            sess_b4 = LivingFoldSession.load_session(saved_p, model, tok, eng, device=device, verify=True)
            sess_b4.config.apply_clr_cooling = True
            sess_b4.config.suppress_cooled_cold_blocks = True
            rev_b4 = sess_b4.ingest_revision(rev_text, apply_clr_cooling=True)
            b4_dir = sess_b4.answer_session(q_direct, max_new_tokens=16)
            b4_comp = sess_b4.answer_session(q_proj, max_new_tokens=16)
            b4_unrel = sess_b4.answer_session(q_b, max_new_tokens=16)

            # Audit unfold check: strictly verify historical old_city from immutable cold_block_texts ALONE (never aud.text!)
            audit_cold_only_ok = False
            if ca.admitted and ca.entry_id is not None:
                aud = sess_b4.unfold_audit(ca.entry_id)
                cold_only_txt = " ".join(aud.cold_block_texts.values())
                audit_cold_only_ok = (w["old_city"].lower() in cold_only_txt.lower())
            unrel_still_hot = bool(
                cb.admitted and cb.entry_id is not None and sess_b4._by_id[cb.entry_id].tier == VISIBILITY_HOT
            )
            vram_mib = _peak_vram_mib(device)

        row_p = {
            "trial": t_idx,
            "old_city": w["old_city"],
            "new_city": w["new_city"],
            "ctrl_city": w["ctrl_city"],
            "s1_admitted": {"a": ca.admitted, "proj": cp.admitted, "b": cb.admitted},
            "s1_natural_proj_source_entries": list(cp.source_entries),
            "lcache_sha256_prefix": sha[:16],
            "nocool_direct_exact": _strict_city_or_code_match(nc_dir.reasoning.text, w["new_city"]),
            "nocool_direct_pred": nc_dir.reasoning.text,
            "nocool_comp_exact": _strict_city_or_code_match(nc_comp.reasoning.text, w["new_city"]),
            "nocool_comp_pred": nc_comp.reasoning.text,
            "nocool_unrel_exact": _strict_city_or_code_match(nc_unrel.reasoning.text, w["ctrl_city"]),
            "nocool_rev_source_blocks": list(sess_nocool._by_id[rev_nc.revision_entry_id].source_blocks),
            "unrel_rev_zero_damage": unrel_rev_zero_damage,
            "unrel_rev_cooled_entries": list(rev_unrel_rcpt.transitive_cooled_entries),
            "unrel_rev_cooled_blocks": list(rev_unrel_rcpt.cooled_cold_blocks),
            "b4_direct_exact": _strict_city_or_code_match(b4_dir.reasoning.text, w["new_city"]),
            "b4_direct_pred": b4_dir.reasoning.text,
            "b4_comp_exact": _strict_city_or_code_match(b4_comp.reasoning.text, w["new_city"]),
            "b4_comp_pred": b4_comp.reasoning.text,
            "b4_unrel_exact": _strict_city_or_code_match(b4_unrel.reasoning.text, w["ctrl_city"]),
            "b4_unrel_pred": b4_unrel.reasoning.text,
            "b4_unrel_still_hot": unrel_still_hot,
            "b4_audit_cold_source_preserved": audit_cold_only_ok,
            "b4_cooled_entries": list(rev_b4.transitive_cooled_entries),
            "b4_cooled_cold_blocks": list(rev_b4.cooled_cold_blocks),
            "b4_entry_k_before": {str(k): v for k, v in rev_b4.entry_k_before.items()},
            "b4_entry_k_after": {str(k): v for k, v in rev_b4.entry_k_after.items()},
            "peak_vram_mib": vram_mib,
        }
        patch_rows.append(row_p)
        print(
            f"  [live_patch t{t_idx}] admit={row_p['s1_admitted']} nat_src={row_p['s1_natural_proj_source_entries']} "
            f"unrel_rev_ok={unrel_rev_zero_damage} | nocool(dir={row_p['nocool_direct_exact']}, comp={row_p['nocool_comp_exact']}) | "
            f"b4(dir={row_p['b4_direct_exact']}, comp={row_p['b4_comp_exact']}, unrel={row_p['b4_unrel_exact']}, hotB={unrel_still_hot}, "
            f"cold_audit={audit_cold_only_ok}, cooled_e={list(rev_b4.transitive_cooled_entries)}, cooled_b={list(rev_b4.cooled_cold_blocks)})",
            flush=True,
        )

    # ==========================================================================
    # TASK 3: Matched Fresh-Snapshot False-Write Abstention Control
    # (Identical distractor documents, independent fresh reloads, equal max_new_tokens=16!)
    # ==========================================================================
    abst_rows: list[dict[str, Any]] = []
    for t_idx in range(n_trials):
        w = patch_pool[t_idx % len(patch_pool)]
        abs_ent = absent_pool[t_idx % len(absent_pool)]
        matched_clauses = [
            (0.20, f"Archival dossier: {w['person_a']} directs the collection at {w['org_a']}."),
            (0.40, f"Registry note: {w['org_a']} is located in the city of {w['old_city']}."),
            (0.62, f"Archival dossier: {w['person_b']} directs the collection at {w['org_b']}."),
            (0.80, f"Registry note: {w['org_b']} is located in the city of {w['ctrl_city']}."),
        ]
        matched_doc = _insert_clauses_into_filler(
            tok, filler_ids, hist_len=hist_len, sink_tokens=4, window_size=window_size, clauses=matched_clauses, rng=rng
        )
        q_pres = f"\nQuestion: In which city is the collection directed by {w['person_a']} located? Answer with ONLY the city name.\nAnswer:"
        q_abs = f"\nQuestion: In which city is the collection directed by {abs_ent} located? Answer with ONLY the city name.\nAnswer:"

        with tempfile.TemporaryDirectory() as td:
            sess_base = LivingFoldSession(
                model, tok, eng, fold_config=fold_cfg, config=PersistentMemoryConfig(tau_write_coherence=0.15)
            )
            sess_base.ingest_tokens(matched_doc, chunk_size=chunk_size)
            snap_p, _ = sess_base.save_session(Path(td) / f"abst_t{t_idx}.lcache")

            # Fork two strictly independent matched sessions from the exact same snapshot!
            sess_pres = LivingFoldSession.load_session(snap_p, model, tok, eng, device=device, verify=True)
            r_pres = sess_pres.answer_session(q_pres, max_new_tokens=16)
            rcpt_pres = sess_pres.consolidate_sleep(
                r_pres, f"Session 1 memory: The collection directed by {w['person_a']} is located in {_first_clean_answer(r_pres.reasoning.text)}."
            )

            sess_abs = LivingFoldSession.load_session(snap_p, model, tok, eng, device=device, verify=True)
            r_abs = sess_abs.answer_session(q_abs, max_new_tokens=16)
            rcpt_abs = sess_abs.consolidate_sleep(
                r_abs, f"Session 1 memory: The collection directed by {abs_ent} is located in {_first_clean_answer(r_abs.reasoning.text)}."
            )

        abst_rows.append(
            {
                "trial": t_idx,
                "present_entity": w["person_a"],
                "present_pred": r_pres.reasoning.text,
                "present_exact": _strict_city_or_code_match(r_pres.reasoning.text, w["old_city"]),
                "present_write_coherence_capital": r_pres.reasoning.write_coherence_capital,
                "present_admitted": rcpt_pres.admitted,
                "absent_entity": abs_ent,
                "absent_pred": r_abs.reasoning.text,
                "absent_write_coherence_capital": r_abs.reasoning.write_coherence_capital,
                "absent_admitted": rcpt_abs.admitted,
                "absent_rejected_cleanly": not rcpt_abs.admitted,
                "absent_reason": rcpt_abs.reason,
            }
        )
        print(
            f"  [false_write t{t_idx}] present={w['person_a']!r} C={r_pres.reasoning.write_coherence_capital:.4f} admit={rcpt_pres.admitted} | "
            f"absent={abs_ent!r} C={r_abs.reasoning.write_coherence_capital:.4f} rejected={not rcpt_abs.admitted}",
            flush=True,
        )

    def _rate(vals: list[bool]) -> float:
        return round(sum(1 for v in vals if v) / max(1, len(vals)), 4)

    summary = {
        "sleep_multihop_5": {
            "n": len(sleep_rows),
            "s1_exact_rate": _rate([r["s1_exact"] for r in sleep_rows]),
            "consolidation_admit_rate": _rate([r["consolidation_admitted"] for r in sleep_rows]),
            "window_only_rate": _rate([r["window_only_exact"] for r in sleep_rows]),
            "stateless_rate": _rate([r["stateless_exact"] for r in sleep_rows]),
            "b4_living_rate": _rate([r["b4_exact"] for r in sleep_rows]),
            "mcnemar_b4_vs_stateless": _mcnemar_exact(
                [r["b4_exact"] for r in sleep_rows], [r["stateless_exact"] for r in sleep_rows]
            ),
        },
        "live_contradiction_patch": {
            "n": len(patch_rows),
            "s1_a_admit_rate": _rate([r["s1_admitted"]["a"] for r in patch_rows]),
            "s1_proj_admit_rate": _rate([r["s1_admitted"]["proj"] for r in patch_rows]),
            "s1_b_admit_rate": _rate([r["s1_admitted"]["b"] for r in patch_rows]),
            "nocool_direct_rate": _rate([r["nocool_direct_exact"] for r in patch_rows]),
            "nocool_comp_rate": _rate([r["nocool_comp_exact"] for r in patch_rows]),
            "nocool_unrel_rate": _rate([r["nocool_unrel_exact"] for r in patch_rows]),
            "unrel_rev_zero_damage_rate": _rate([r["unrel_rev_zero_damage"] for r in patch_rows]),
            "b4_direct_rate": _rate([r["b4_direct_exact"] for r in patch_rows]),
            "b4_comp_rate": _rate([r["b4_comp_exact"] for r in patch_rows]),
            "b4_unrel_rate": _rate([r["b4_unrel_exact"] for r in patch_rows]),
            "b4_unrel_still_hot_rate": _rate([r["b4_unrel_still_hot"] for r in patch_rows]),
            "b4_audit_cold_source_preserved_rate": _rate([r["b4_audit_cold_source_preserved"] for r in patch_rows]),
            "mcnemar_comp_b4_vs_nocool": _mcnemar_exact(
                [r["b4_comp_exact"] for r in patch_rows], [r["nocool_comp_exact"] for r in patch_rows]
            ),
        },
        "false_write_abstention": {
            "n": len(abst_rows),
            "present_admit_rate": _rate([r["present_admitted"] for r in abst_rows]),
            "absent_rejection_rate": _rate([r["absent_rejected_cleanly"] for r in abst_rows]),
            "mean_present_c_write": round(
                sum(r["present_write_coherence_capital"] for r in abst_rows) / max(1, len(abst_rows)), 4
            ),
            "mean_absent_c_write": round(
                sum(r["absent_write_coherence_capital"] for r in abst_rows) / max(1, len(abst_rows)), 4
            ),
            "mcnemar_present_vs_absent_admit": _mcnemar_exact(
                [r["present_admitted"] for r in abst_rows], [r["absent_admitted"] for r in abst_rows]
            ),
        },
    }

    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "unknown"

    payload = {
        "benchmark": "v15_b4_persistent_memory_and_living_clr",
        "split": "confirmatory_held_out" if args.split == "confirmatory" else "dev",
        "locked_sha": git_sha,
        "model": model_label,
        "pack_preset": args.pack_preset,
        "device": str(device),
        "hist_len": hist_len,
        "n_trials": n_trials,
        "seed": eff_seed,
        "corpus_sha256": corpus_sha,
        "summary": summary,
        "sleep_multihop_5": sleep_rows,
        "live_contradiction_patch": patch_rows,
        "false_write_abstention": abst_rows,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {out_p} in {payload['total_elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
