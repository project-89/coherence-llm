"""Honest RULER Long-Context Stress Suite: Exact Full KV vs Window-Only vs Unquantized FP16 Quest vs Clean 4-bit IR FoldKV.

Implements all 4 NVIDIA RULER task families (Hsieh et al., 2024) on identical prompts & archived blocks:
  1. Retrieval      : niah_single (S2), niah_multikey (MK2, 8 keys), niah_multivalue (MV, 4 scattered values)
  2. Multi-Hop      : vt (Variable Tracking, 4-hop chain scattered across archived blocks)
  3. Aggregation    : cwe (Common Words Extraction — 10 common words scattered uniformly across every block)
  4. Multi-Doc QA   : qa_single_doc (semantic question answering over multi-document haystack)

Compares 5 arms on identical real-text / RULER prompts (with mandatory window_only_k0 floor control):
  - exact_full_kv       : Uncompressed BF16 attention ceiling
  - window_only_k0      : Sinks + sliding window W=256 only (floor control)
  - quest_fp16_k8       : Published unquantized FP16 Quest (min/max per head, 512 B/head/blk)
  - ir_centroid_4bit_k8 : FoldKVCache 4-bit clean pre-RoPE IR centroid (~53 B/head/blk, k=8)
  - ir_centroid_4bit_k16: FoldKVCache 4-bit clean pre-RoPE IR centroid (~53 B/head/blk, k=16)

Radical-honesty expectation:
  - Retrieval & single-doc QA should hold up well under reversible unfold (scaling with k).
  - Multi-hop VT degrades under small k and improves with larger k.
  - Global whole-document aggregation (CWE) is expected to collapse for EVERY top-k block-sparse
    cache (BOTH unquantized FP16 Quest AND FoldKVCache) due to information-theoretic coverage limits.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from coherence_llm.memory.hooks import _apply_norm_tensor
from coherence_llm.memory.monoid_fold import MonoidFoldConfig, MonoidFoldLayer
from coherence_llm.memory.quant import pack_kivi_groupwise, quantize_4bit_clean, quantize_nbit_clean, unpack_kivi_groupwise
from coherence_llm.memory.rope import apply_rope, invert_rope, rope_cos_sin
from coherence_llm.model_adapter import compute_rope_ir_mask, extract_inv_freq, get_attention_module, get_transformer_layers


_WORD_POOL = [
    "amber", "anchor", "anvil", "apple", "arbor", "arrow", "aspen", "atlas", "badge", "baker",
    "banjo", "baron", "basin", "beacon", "beech", "berry", "bison", "blade", "bloom", "board",
    "bough", "boxer", "braid", "brass", "briar", "brick", "bride", "brook", "brush", "bugle",
    "cabin", "cable", "cairn", "camel", "canal", "canoe", "caper", "cargo", "carol", "cedar",
    "chalk", "charm", "chase", "chess", "chime", "cider", "cigar", "clamp", "clash", "clasp",
    "cliff", "cloak", "clock", "cloth", "cloud", "clove", "clown", "coach", "coast", "cobra",
    "comet", "coral", "couch", "court", "craft", "crane", "crate", "creek", "crest", "crisp",
    "crown", "crumb", "crust", "cubic", "curry", "curve", "cycle", "daisy", "dance", "delta",
    "depot", "derby", "devil", "diner", "dingo", "diver", "dodge", "donor", "dough", "drake",
    "drape", "drift", "drill", "drink", "drone", "drove", "dryer", "eagle", "earth", "easel",
    "ebony", "egret", "elder", "ember", "entry", "epoch", "fable", "facet", "ferry", "fiber",
    "field", "fiend", "finch", "fjord", "flame", "flank", "flare", "flask", "flesh", "flint",
    "flock", "flood", "floor", "flora", "floss", "flour", "fluke", "flute", "focus", "forge",
    "forum", "foyer", "frame", "frank", "fraud", "frock", "frost", "froth", "fruit", "fudge",
    "gable", "gavel", "gecko", "genie", "genre", "ghost", "giant", "girth", "glade", "gland",
    "glare", "glass", "glaze", "gleam", "glide", "glint", "globe", "gloom", "glory", "gloss",
    "glove", "gnome", "goose", "gorge", "gouge", "gourd", "grace", "grade", "graft", "grain",
    "grand", "grant", "grape", "graph", "grasp", "grass", "grate", "grave", "gravy", "graze",
    "grebe", "greed", "green", "greet", "grief", "grill", "grime", "grind", "gripe", "groan",
    "groin", "groom", "grope", "gross", "group", "grout", "grove", "growl", "gruel", "grunt",
    "guard", "guava", "guest", "guide", "guild", "guile", "guilt", "guise", "gulch", "gully",
    "gumbo", "gummy", "guppy", "gusto", "habit", "haiku", "halve", "handy", "harpy", "haste",
    "hatch", "hater", "haunt", "haven", "havoc", "hazel", "heave", "heavy", "hedge", "hefty",
    "heist", "helix", "hello", "hence", "heron", "hilly", "hinge", "hippo", "hitch", "hoard",
    "hobby", "hoist", "holly", "homer", "honey", "honor", "horde", "horny", "horse", "hotel",
    "hound", "house", "hovel", "hover", "howdy", "human", "humid", "humor", "humph", "humus",
    "hunch", "hunky", "hurry", "husky", "hussy", "hutch", "hydro", "hyena", "hymen", "hyper",
]

_QA_DOCS = [
    ("Meridian Observatory", "Dr. Helena Vance", "Valparaiso", "1984", "infrared spectrometer"),
    ("Kestrel Tidal Station", "Prof. Marcus Thorne", "Reykjavik", "1991", "acoustic current profiler"),
    ("Boreal Seed Vault", "Dr. Ingrid Solberg", "Tromso", "2008", "cryogenic humidity monitor"),
    ("Solstice Glassworks", "Arturo Castellanos", "Toledo", "1977", "borosilicate annealing kiln"),
    ("Albatross Cartography", "Capt. Evelyn Mercer", "Halifax", "1963", "bathymetric sonar array"),
    ("Cinnabar Botanicals", "Dr. Kenji Takahashi", "Sapporo", "2012", "alkaloid chromatography lab"),
    ("Cobalt Acoustic Guild", "Nadia Kowalski", "Gdansk", "1989", "anechoic resonance chamber"),
    ("Saffron Textile Mill", "Rohan Deshmukh", "Jaipur", "1956", "jacquard loom regulator"),
    ("Osprey Alpine Survey", "Lukas Lindner", "Innsbruck", "1999", "barometric altimeter ring"),
    ("Vesper Chronometry", "Claire Beaumont", "Besancon", "1972", "quartz oscillator furnace"),
    ("Basalt Core Archive", "Dr. Tomas Herrera", "Punta Arenas", "2003", "ice-core mass spectrometer"),
    ("Linden Paper Foundry", "Henrik Lindholm", "Uppsala", "1968", "cotton-rag cylinder press"),
]


def _pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(model_id: str, device: torch.device, dtype: torch.dtype):
    tf_major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": dtype} if tf_major >= 5 else {"torch_dtype": dtype}
    return AutoModelForCausalLM.from_pretrained(model_id, **kw).to(device).eval()


def _fallback_filler_text() -> str:
    base = (
        "The harbor ledger recorded calm tides along the eastern breakwater while coastal vessels "
        "unloaded timber, salt, wool, copper wire, and lantern oil before evening fog settled over "
        "the stone pier and customs warehouse. Clerks tallied weights and manifests carefully. "
    )
    return base * 800


def _inject_spans_into_haystack(
    tok: Any,
    filler_ids: list[int],
    spans: list[str],
    *,
    hist_len: int,
    sink_tokens: int,
    window_size: int,
    rng: random.Random,
    offset: int,
) -> list[int]:
    """Place `spans` evenly across [10%, 75%] of the archived region so every span is strictly evicted."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    span_toks = [tok.encode(s, add_special_tokens=False) for s in spans]
    total_span = sum(len(t) for t in span_toks)
    archived_lo = sink_tokens + 16
    archived_hi = hist_len - window_size - 32
    assert archived_hi - archived_lo > total_span + 16, f"hist_len={hist_len} too small for spans ({total_span}) + window ({window_size})"

    # Compute disjoint insertion offsets inside the archived region
    n = len(spans)
    usable = archived_hi - archived_lo - total_span
    gap = max(8, usable // (n + 1))
    cursor = offset % max(1, len(filler_ids) - hist_len - 256)

    out: list[int] = list(bos)
    # Initial prefix before first archived span
    lead = max(0, archived_lo - len(out) + gap // 2)
    out.extend(filler_ids[cursor : cursor + lead])
    cursor += lead
    for idx, st in enumerate(span_toks):
        out.extend(st)
        if idx < n - 1:
            jitter = min(8, gap // 4)
            seg = max(4, gap + (rng.randint(-jitter, jitter) if jitter > 0 else 0))
            out.extend(filler_ids[cursor : cursor + seg])
            cursor += seg
    rem = hist_len - len(out)
    assert rem >= window_size, f"Remaining tail {rem} < window_size {window_size}"
    out.extend(filler_ids[cursor : cursor + rem])
    return out[:hist_len]


def build_ruler_tasks(
    tok: Any,
    corpus_text: str,
    *,
    hist_len: int,
    window_size: int,
    sink_tokens: int,
    n_per_task: int,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    filler_ids = tok.encode(corpus_text[:350_000], add_special_tokens=False)
    if len(filler_ids) < hist_len + 2048:
        filler_ids = filler_ids * ((hist_len + 2048) // max(1, len(filler_ids)) + 2)

    tasks: dict[str, list[dict[str, Any]]] = {
        "niah_single": [],
        "niah_multikey": [],
        "niah_multivalue": [],
        "vt_multihop": [],
        "cwe_aggregation": [],
        "qa_multidoc": [],
    }

    for i in range(n_per_task):
        offset = (i * 5171 + 137) % max(1, len(filler_ids) - hist_len - 512)

        # 1a. NIAH-Single (S2)
        key_w = _WORD_POOL[(i * 7 + 3) % len(_WORD_POOL)]
        val_s = f"{rng.randint(1000000, 9999999)}"
        hist = _inject_spans_into_haystack(
            tok, filler_ids,
            [f"\nOne of the special magic numbers for {key_w} is: {val_s}.\n"],
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset,
        )
        q_s = f"\nQuestion: What is the special magic number for {key_w} mentioned in the provided text?\nAnswer: The special magic number for {key_w} mentioned in the provided text is "
        tasks["niah_single"].append({
            "idx": i, "hist_ids": hist, "q_ids": tok.encode(q_s, add_special_tokens=False),
            "targets": [val_s], "max_new_tokens": 10,
        })

        # 1b. NIAH-MultiKey (MK2: 8 distinct keys buried, query 1)
        keys_mk = rng.sample(_WORD_POOL, 8)
        vals_mk = [f"{rng.randint(1000000, 9999999)}" for _ in range(8)]
        target_idx = i % 8
        spans_mk = [f"\nOne of the special magic numbers for {k} is: {v}.\n" for k, v in zip(keys_mk, vals_mk)]
        hist_mk = _inject_spans_into_haystack(
            tok, filler_ids, spans_mk,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 311,
        )
        tk, tv = keys_mk[target_idx], vals_mk[target_idx]
        q_mk = f"\nQuestion: What is the special magic number for {tk} mentioned in the provided text?\nAnswer: The special magic number for {tk} mentioned in the provided text is "
        tasks["niah_multikey"].append({
            "idx": i, "hist_ids": hist_mk, "q_ids": tok.encode(q_mk, add_special_tokens=False),
            "targets": [tv], "max_new_tokens": 10,
        })

        # 1c. NIAH-MultiValue (MV: 4 distinct values for the SAME key scattered across archived blocks)
        key_mv = _WORD_POOL[(i * 11 + 19) % len(_WORD_POOL)]
        vals_mv = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        spans_mv = [f"\nOne of the special magic numbers for {key_mv} is: {v}.\n" for v in vals_mv]
        hist_mv = _inject_spans_into_haystack(
            tok, filler_ids, spans_mv,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 617,
        )
        q_mv = f"\nQuestion: What are all the special magic numbers for {key_mv} mentioned in the provided text?\nAnswer: The special magic numbers for {key_mv} mentioned in the provided text are: "
        tasks["niah_multivalue"].append({
            "idx": i, "hist_ids": hist_mv, "q_ids": tok.encode(q_mv, add_special_tokens=False),
            "targets": vals_mv, "max_new_tokens": 36,
        })

        # 2. Variable Tracking (VT: 4-hop chain scattered across archived blocks)
        vnames = rng.sample(
            ["ALPHA", "BRAVO", "CINDER", "DELTA", "ECHO", "FLINT", "GRANITE", "HARBOR", "IVORY", "JASPER", "KELP", "LOTUS"],
            4,
        )
        vnum = f"{rng.randint(10000, 99999)}"
        spans_vt = [
            f"\nVAR {vnames[0]} = {vnum}\n",
            f"\nVAR {vnames[1]} = {vnames[0]}\n",
            f"\nVAR {vnames[2]} = {vnames[1]}\n",
            f"\nVAR {vnames[3]} = {vnames[2]}\n",
        ]
        hist_vt = _inject_spans_into_haystack(
            tok, filler_ids, spans_vt,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 911,
        )
        q_vt = (
            f"\nExample: If VAR A = 111, VAR B = A, VAR C = B, the variables assigned 111 are: A, B, C.\n"
            f"Question: Find all 4 variables in the text above that are assigned the value {vnum}.\n"
            f"Answer: The 4 variables assigned the value {vnum} are: "
        )
        tasks["vt_multihop"].append({
            "idx": i, "hist_ids": hist_vt, "q_ids": tok.encode(q_vt, add_special_tokens=False),
            "targets": vnames, "max_new_tokens": 28,
        })

        # 3. Common Words Extraction (CWE: 10 common words repeated 15x uniformly across the entire context)
        chosen = rng.sample(_WORD_POOL, 180)
        common_words = chosen[:10]
        uncommon_words = chosen[10:]
        bag = []
        for w in common_words:
            bag.extend([w] * 15)
        for w in uncommon_words:
            bag.extend([w] * rng.choice([1, 2]))
        rng.shuffle(bag)
        # Dynamically extend numbered word list until exact hist_len tokens are reached (scales cleanly to 16K–128K+)
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        header_ids = tok.encode(
            "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n",
            add_special_tokens=False,
        )
        cwe_ids: list[int] = list(bos) + list(header_ids)
        realized_counts: dict[str, int] = {}
        idx_num = 1
        while len(cwe_ids) < hist_len:
            for w in bag:
                piece_ids = tok.encode(f"{idx_num}. {w} ", add_special_tokens=False)
                if len(cwe_ids) + len(piece_ids) > hist_len:
                    rem = hist_len - len(cwe_ids)
                    cwe_ids.extend(piece_ids[:rem])
                    break
                cwe_ids.extend(piece_ids)
                realized_counts[w] = realized_counts.get(w, 0) + 1
                idx_num += 1
                if len(cwe_ids) >= hist_len:
                    break
        hist_cwe = cwe_ids[:hist_len]
        assert len(hist_cwe) == hist_len, f"CWE hist_len mismatch: {len(hist_cwe)} != {hist_len}"
        # Recompute true top-10 frequency targets directly from the realized truncated word list
        ranked_words = sorted(realized_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top10_realized = [w for w, _ in ranked_words[:10]]
        q_cwe = (
            "\nQuestion: List the 10 most common words that appear most frequently in the numbered list above, separated by commas.\n"
            "Answer: The 10 most common words are: "
        )
        tasks["cwe_aggregation"].append({
            "idx": i, "hist_ids": hist_cwe, "q_ids": tok.encode(q_cwe, add_special_tokens=False),
            "targets": top10_realized, "max_new_tokens": 36,
        })

        # 4. Multi-Doc QA (8 factual mini-documents embedded in haystack, natural language question)
        docs = rng.sample(_QA_DOCS, 8)
        tgt_doc = docs[i % len(docs)]
        spans_qa = [
            f"\nDocument [{org}]: Founded in {yr} in {city}, {org} is directed by {lead} and operates a specialized {inst}.\n"
            for (org, lead, city, yr, inst) in docs
        ]
        hist_qa = _inject_spans_into_haystack(
            tok, filler_ids, spans_qa,
            hist_len=hist_len, sink_tokens=sink_tokens, window_size=window_size, rng=rng, offset=offset + 1231,
        )
        org, lead, city, yr, inst = tgt_doc
        q_qa = f"\nQuestion: Based on the documents above, who directs {org} and in which city is it located?\nAnswer: {org} is directed by "
        tasks["qa_multidoc"].append({
            "idx": i, "hist_ids": hist_qa, "q_ids": tok.encode(q_qa, add_special_tokens=False),
            "targets": [lead, city], "max_new_tokens": 22,
        })

    return tasks


def _score_recall(generated: str, targets: list[str]) -> float:
    low = generated.lower()
    hits = sum(1 for t in targets if t.lower() in low)
    return hits / max(1, len(targets))


def _dedup_halo_scores(
    k_arch_flat: torch.Tensor,
    v_arch_flat: torch.Tensor,
    top_idx: torch.Tensor,
    *,
    block_size: int,
    halo: int,
    n_arch: int,
    q_lab: torch.Tensor,
    n_groups: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather top-k blocks with +-halo boundary expansion, ascending deduplicated before softmax."""
    n_kv = k_arch_flat.shape[1]
    L_cur = top_idx.shape[2]
    k_eff = top_idx.shape[3]
    span = block_size + 2 * halo
    dev = k_arch_flat.device
    offsets = torch.arange(-halo, block_size + halo, device=dev, dtype=torch.long)
    pos = top_idx[0].unsqueeze(-1) * block_size + offsets.view(1, 1, 1, span)
    valid = (pos >= 0) & (pos < n_arch)
    pos_flat = pos.reshape(n_kv, L_cur, k_eff * span)
    valid_flat = valid.reshape(n_kv, L_cur, k_eff * span)
    sort_key = torch.where(valid_flat, pos_flat, torch.full_like(pos_flat, n_arch + 1))
    sorted_pos, _ = torch.sort(sort_key, dim=-1)
    is_valid = sorted_pos < n_arch
    is_dup = torch.zeros_like(is_valid)
    is_dup[..., 1:] = (sorted_pos[..., 1:] == sorted_pos[..., :-1]) & is_valid[..., 1:]
    keep = is_valid & (~is_dup)

    safe_pos = sorted_pos.clamp(0, n_arch - 1)
    h_idx = torch.arange(n_kv, device=dev).view(n_kv, 1, 1)
    k_u = k_arch_flat[0][h_idx, safe_pos].unsqueeze(0)
    v_u = v_arch_flat[0][h_idx, safe_pos].unsqueeze(0)
    keep_exp = keep.unsqueeze(0).repeat_interleave(n_groups, dim=1) if n_groups > 1 else keep.unsqueeze(0)
    k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
    v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u

    sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling
    sc_u = sc_u.masked_fill(~keep_exp, -1e9)
    return sc_u, v_u_exp


def _run_model_ruler(
    model: Any,
    tok: Any,
    tasks: dict[str, list[dict[str, Any]]],
    *,
    device: torch.device,
    block_size: int = 32,
    sink_tokens: int = 4,
    window_size: int = 256,
    cold_bits: int = 3,
    envelope_bits: int = 4,
    halo: int = 8,
    checkpoint_path: Path | None = None,
    meta_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    cfg = model.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    n_groups = n_q // n_kv
    d_h = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
    inv_freq = extract_inv_freq(model).to(device=device, dtype=torch.float32)
    ir_mask = compute_rope_ir_mask(inv_freq, d_h, block_size=block_size).to(device=device)
    n_ir = int(ir_mask.sum().item())
    env_cut = math.ceil(n_layers / 3)
    b_cent = (n_ir + 1) // 2 + 4
    b_env = 2 * (math.ceil(n_ir * envelope_bits / 8.0) + 4)
    b_adapt = round((env_cut * b_env + (n_layers - env_cut) * b_cent) / n_layers, 2)

    arm_specs = [
        ("exact_full_kv", "exact", 0),
        ("window_only_k0", "window", 0),
        ("monoid_lossy_off", "monoid_lossy", 0),
        ("monoid_unfold_on", "monoid_unfold", 8),
        ("quest_fp16_k8", "quest_fp16", 8),
        ("foldkv_v03_centroid_k8", "ir_4bit", 8),
        ("foldkv_v04_adaptive_k8", "adaptive_halo", 8),
        ("foldkv_v04_adaptive_k16", "adaptive_halo", 16),
    ]

    summary: dict[str, Any] = {
        "meta_bytes_per_head_block": {
            "quest_fp16_k8": float(d_h * 4),
            "foldkv_v03_centroid_k8": float(b_cent),
            "foldkv_v04_adaptive_k8": b_adapt,
            "foldkv_v04_adaptive_k16": b_adapt,
        },
        "tasks": {},
    }

    for task_name, items in tasks.items():
        task_res: dict[str, list[float]] = {name: [] for name, _, _ in arm_specs}
        sample_outs: dict[str, str] = {}
        for item in items:
            hist_ids = torch.tensor([item["hist_ids"]], device=device, dtype=torch.long)
            q_ids = torch.tensor([item["q_ids"]], device=device, dtype=torch.long)
            L_hist = hist_ids.shape[1]
            L_q = q_ids.shape[1]
            max_new = int(item["max_new_tokens"])

            with torch.inference_mode():
                out_h = model(input_ids=hist_ids, use_cache=True)
                pkv = out_h.past_key_values

                # Snapshot exact immutable history [:, :, :L_hist, :] before any follow-up call
                hist_k = [pkv.layers[l].keys[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]
                hist_v = [pkv.layers[l].values[:, :, :L_hist, :].detach().clone() for l in range(n_layers)]

                n_arch_tok = ((L_hist - sink_tokens - window_size) // block_size) * block_size
                arch_end = sink_tokens + n_arch_tok
                win_start = arch_end
                n_blk = n_arch_tok // block_size

                pos_arch = torch.arange(sink_tokens, arch_end, device=device, dtype=torch.float32)
                cos_a, sin_a = rope_cos_sin(inv_freq, pos_arch)
                cos_a = cos_a.view(1, 1, n_arch_tok, d_h)
                sin_a = sin_a.view(1, 1, n_arch_tok, d_h)
                mean_pos = pos_arch.view(n_blk, block_size).mean(dim=1)
                cos_b, sin_b = rope_cos_sin(inv_freq, mean_pos)
                cos_b = cos_b.view(1, 1, n_blk, d_h)
                sin_b = sin_b.view(1, 1, n_blk, d_h)
                pos_full = torch.arange(0, L_hist, device=device, dtype=torch.float32)
                cos_f, sin_f = rope_cos_sin(inv_freq, pos_full)
                cos_f = cos_f.view(1, 1, L_hist, d_h)
                sin_f = sin_f.view(1, 1, L_hist, d_h)

                layer_state: list[dict[str, Any]] = []
                for l in range(n_layers):
                    k_all, v_all = hist_k[l], hist_v[l]
                    k_sw = torch.cat([k_all[:, :, :sink_tokens, :], k_all[:, :, win_start:, :]], dim=2)
                    v_sw = torch.cat([v_all[:, :, :sink_tokens, :], v_all[:, :, win_start:, :]], dim=2)
                    k_arch = k_all[:, :, sink_tokens:arch_end, :]
                    v_arch = v_all[:, :, sink_tokens:arch_end, :]
                    assert k_sw.shape[2] == sink_tokens + (L_hist - win_start)

                    # Cold 3-bit KIVI unpacked blocks
                    if cold_bits in (2, 3, 4):
                        packed = pack_kivi_groupwise(k_arch, v_arch, n_bits=cold_bits, group_size=64, offload_to_cpu=False)
                        ku, vu = unpack_kivi_groupwise(packed, device=device, dtype=k_all.dtype)
                        k_cold_flat, v_cold_flat = ku, vu
                        k_cold = ku.view(1, n_kv, n_blk, block_size, d_h)
                        v_cold = vu.view(1, n_kv, n_blk, block_size, d_h)
                    else:
                        k_cold_flat, v_cold_flat = k_arch, v_arch
                        k_cold = k_arch.view(1, n_kv, n_blk, block_size, d_h)
                        v_cold = v_arch.view(1, n_kv, n_blk, block_size, d_h)

                    k_pre_full = invert_rope(k_all.float(), cos_f, sin_f).to(dtype=k_all.dtype)
                    k_pre = invert_rope(k_arch.float(), cos_a, sin_a).view(1, n_kv, n_blk, block_size, d_h)

                    # Exact published Quest FP16 (post-RoPE min/max per KV head, stored in FP16)
                    k_lab_blk = k_arch.float().view(1, n_kv, n_blk, block_size, d_h)
                    q_min = k_lab_blk.amin(dim=3).to(torch.float16).float()
                    q_max = k_lab_blk.amax(dim=3).to(torch.float16).float()

                    # Exact FoldKVLayer clean 4-bit lab-frame IR centroid
                    k_pre_ir = torch.where(ir_mask.view(1, 1, 1, 1, d_h), k_pre, torch.zeros_like(k_pre))
                    norms = k_pre_ir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    c_pre = (k_pre_ir / norms).mean(dim=3) * norms.mean(dim=3)
                    c_lab = apply_rope(c_pre, cos_b, sin_b)
                    c_ir_4b = quantize_4bit_clean(c_lab, mask=ir_mask, mode="nearest").float()

                    st_l: dict[str, Any] = {
                        "k_full": k_all, "v_full": v_all,
                        "k_pre_full": k_pre_full,
                        "k_sw": k_sw, "v_sw": v_sw,
                        "k_cold": k_cold, "v_cold": v_cold,
                        "k_cold_flat": k_cold_flat, "v_cold_flat": v_cold_flat,
                        "q_min": q_min, "q_max": q_max,
                        "c_ir_4b": c_ir_4b,
                    }
                    if l < env_cut:
                        k_ir_mp = apply_rope(k_pre_ir, cos_b.unsqueeze(3), sin_b.unsqueeze(3))
                        st_l["env_min"] = quantize_nbit_clean(k_ir_mp.amin(dim=3), mask=ir_mask, n_bits=envelope_bits, mode="floor").float()
                        st_l["env_max"] = quantize_nbit_clean(k_ir_mp.amax(dim=3), mask=ir_mask, n_bits=envelope_bits, mode="ceil").float()
                    layer_state.append(st_l)

                del out_h, pkv, hist_k, hist_v

                for arm_name, selector, k_unfold in arm_specs:
                    # Stateful KV suffix appended during question + greedy decode
                    dyn_k: list[torch.Tensor | None] = [None] * n_layers
                    dyn_v: list[torch.Tensor | None] = [None] * n_layers
                    monoid_layers: list[MonoidFoldLayer] | None = None
                    if selector in ("monoid_lossy", "monoid_unfold"):
                        mcfg = MonoidFoldConfig(
                            sink_tokens=sink_tokens,
                            exact_window=window_size,
                            rung="floor",
                            retain_evicted=(selector == "monoid_unfold"),
                            auto_unfold_k=(k_unfold if selector == "monoid_unfold" else 0),
                            unfold_span=8,
                            unfold_cap=160,
                            ir_block_size=block_size,
                        )
                        monoid_layers = []
                        for l in range(n_layers):
                            ml = MonoidFoldLayer(layer_idx=l, head_dim=d_h, config=mcfg, inv_freq=inv_freq)
                            ml.append_tokens(layer_state[l]["k_pre_full"], layer_state[l]["v_full"], positions=pos_full)
                            monoid_layers.append(ml)

                    def _make_fwd(layer_idx: int, attn_mod: Any, st: dict[str, Any]):
                        scaling = getattr(attn_mod, "scaling", 1.0 / math.sqrt(d_h))

                        def _fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, cache_position=None, **kw):
                            B_sz, L_cur, _ = hidden_states.shape
                            q = attn_mod.q_proj(hidden_states).view(B_sz, L_cur, n_q, d_h).transpose(1, 2)
                            k_new = attn_mod.k_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                            v_new = attn_mod.v_proj(hidden_states).view(B_sz, L_cur, n_kv, d_h).transpose(1, 2)
                            if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                                q = _apply_norm_tensor(attn_mod.q_norm, q)
                            if hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None:
                                k_new = _apply_norm_tensor(attn_mod.k_norm, k_new)

                            pos_c = cache_position.to(device=device, dtype=torch.float32)
                            if position_embeddings is not None:
                                cos_c, sin_c = position_embeddings
                                cos_c = cos_c.unsqueeze(1).to(dtype=q.dtype)
                                sin_c = sin_c.unsqueeze(1).to(dtype=q.dtype)
                            else:
                                cos_c, sin_c = rope_cos_sin(inv_freq, pos_c)
                                cos_c = cos_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)
                                sin_c = sin_c.view(1, 1, L_cur, d_h).to(dtype=q.dtype)

                            q_pre = q.float()
                            q_lab = apply_rope(q, cos_c, sin_c)

                            if monoid_layers is not None:
                                ml = monoid_layers[layer_idx]
                                out = ml.attend_chunk(q_lab, q, k_new, v_new, pos_c, scaling=scaling)
                                ml.append_tokens(k_new, v_new, positions=pos_c)
                                out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                                return attn_mod.o_proj(out), None

                            k_lab_new = apply_rope(k_new, cos_c, sin_c)

                            if dyn_k[layer_idx] is None:
                                dyn_k[layer_idx] = k_lab_new
                                dyn_v[layer_idx] = v_new
                            else:
                                dyn_k[layer_idx] = torch.cat([dyn_k[layer_idx], k_lab_new], dim=2)
                                dyn_v[layer_idx] = torch.cat([dyn_v[layer_idx], v_new], dim=2)

                            k_suf = dyn_k[layer_idx]
                            v_suf = dyn_v[layer_idx]
                            assert k_suf is not None and v_suf is not None

                            if selector == "exact":
                                k_cat = torch.cat([st["k_full"], k_suf], dim=2)
                                v_cat = torch.cat([st["v_full"], v_suf], dim=2)
                                k_exp = k_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_cat
                                v_exp = v_cat.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_cat
                                scores = torch.matmul(q_lab.float(), k_exp.float().transpose(-2, -1)) * scaling
                                if L_cur > 1:
                                    n_pre_tot = k_cat.shape[2] - L_cur
                                    cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                                    scores[:, :, :, n_pre_tot:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)
                                probs = F.softmax(scores, dim=-1).to(dtype=v_exp.dtype)
                                out = torch.matmul(probs, v_exp)
                                out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                                return attn_mod.o_proj(out), None

                            # Hot SW + dynamic suffix
                            k_base = torch.cat([st["k_sw"], k_suf], dim=2)
                            v_base = torch.cat([st["v_sw"], v_suf], dim=2)
                            k_b_exp = k_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_base
                            v_b_exp = v_base.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_base
                            sc_base = torch.matmul(q_lab.float(), k_b_exp.float().transpose(-2, -1)) * scaling
                            if L_cur > 1:
                                n_pre_b = k_base.shape[2] - L_cur
                                cm = torch.triu(torch.ones(L_cur, L_cur, device=device, dtype=torch.bool), diagonal=1)
                                sc_base[:, :, :, n_pre_b:].masked_fill_(cm.view(1, 1, L_cur, L_cur), -1e9)

                            if selector == "window" or k_unfold <= 0 or n_blk == 0:
                                probs = F.softmax(sc_base, dim=-1).to(dtype=v_b_exp.dtype)
                                out = torch.matmul(probs, v_b_exp)
                                out = out.transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                                return attn_mod.o_proj(out), None

                            k_eff = min(k_unfold, n_blk)
                            q_g = q_lab.float().view(B_sz, n_kv, n_groups, L_cur, d_h)
                            if selector == "quest_fp16":
                                qp = F.relu(q_g)
                                qn = q_g - qp
                                sc_blk = (
                                    torch.einsum("bhgld,bhnd->bhgln", qp, st["q_max"])
                                    + torch.einsum("bhgld,bhnd->bhgln", qn, st["q_min"])
                                ) * scaling
                            elif selector == "adaptive_halo" and layer_idx < env_cut:
                                qp = F.relu(q_g)
                                qn = q_g - qp
                                sc_blk = (
                                    torch.einsum("bhgld,bhnd->bhgln", qp, st["env_max"])
                                    + torch.einsum("bhgld,bhnd->bhgln", qn, st["env_min"])
                                ) * scaling
                            else:
                                sc_blk = torch.einsum("bhgld,bhnd->bhgln", q_g, st["c_ir_4b"]) * scaling

                            # Exact per-position top-k selection per KV head [1, n_kv, L_cur, k_eff]
                            top_idx = torch.topk(sc_blk.amax(dim=2), k=k_eff, dim=-1).indices
                            if selector == "adaptive_halo" and halo > 0:
                                sc_u, v_u_exp = _dedup_halo_scores(
                                    st["k_cold_flat"], st["v_cold_flat"], top_idx,
                                    block_size=block_size, halo=halo, n_arch=n_arch_tok,
                                    q_lab=q_lab, n_groups=n_groups, scaling=scaling,
                                )
                            else:
                                h_idx = torch.arange(n_kv, device=device).view(n_kv, 1, 1)
                                k_u = st["k_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                                v_u = st["v_cold"][0][h_idx, top_idx[0]].view(1, n_kv, L_cur, k_eff * block_size, d_h)
                                k_u_exp = k_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else k_u
                                v_u_exp = v_u.repeat_interleave(n_groups, dim=1) if n_groups > 1 else v_u
                                sc_u = torch.einsum("bhld,bhlud->bhlu", q_lab.float(), k_u_exp.float()) * scaling

                            probs = F.softmax(torch.cat([sc_base, sc_u], dim=-1), dim=-1).to(dtype=v_b_exp.dtype)
                            n_b = k_base.shape[2]
                            out_b = torch.matmul(probs[..., :n_b], v_b_exp)
                            out_u = torch.einsum("bhlu,bhlud->bhld", probs[..., n_b:], v_u_exp)
                            out = (out_b + out_u).transpose(1, 2).contiguous().view(B_sz, L_cur, n_q * d_h)
                            return attn_mod.o_proj(out), None

                        return _fwd

                    orig_fwds = []
                    for l in range(n_layers):
                        attn = get_attention_module(layers[l])
                        orig_fwds.append((attn, attn.forward))
                        attn.forward = _make_fwd(l, attn, layer_state[l])

                    try:
                        # 1. Prefill question tokens
                        q_pos = torch.arange(L_hist, L_hist + L_q, device=device, dtype=torch.long).unsqueeze(0)
                        out_q = model(input_ids=q_ids, position_ids=q_pos, cache_position=q_pos[0], use_cache=False)
                        next_tok = int(out_q.logits[0, -1].argmax().item())
                        gen_ids = [next_tok]
                        cur_pos = L_hist + L_q
                        eos_id = getattr(tok, "eos_token_id", None)

                        # 2. Greedy decode up to max_new tokens (stop early on newline once >= 4 tokens emitted)
                        for step_i in range(max_new - 1):
                            if eos_id is not None and next_tok == eos_id:
                                break
                            if step_i >= 4 and "\n" in tok.decode([next_tok], skip_special_tokens=True):
                                break
                            inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                            p_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                            out_g = model(input_ids=inp, position_ids=p_t, cache_position=p_t[0], use_cache=False)
                            next_tok = int(out_g.logits[0, -1].argmax().item())
                            gen_ids.append(next_tok)
                            cur_pos += 1
                    finally:
                        for attn, ofwd in orig_fwds:
                            attn.forward = ofwd

                    gen_text = tok.decode(gen_ids, skip_special_tokens=True)
                    task_res[arm_name].append(_score_recall(gen_text, item["targets"]))
                    if item["idx"] == 0:
                        sample_outs[arm_name] = gen_text[:160].replace("\n", " ")

                del layer_state
                if device.type == "mps":
                    torch.mps.empty_cache()
                elif device.type == "cuda":
                    torch.cuda.empty_cache()

        summary["tasks"][task_name] = {
            arm: {
                "mean_recall": round(sum(vals) / max(1, len(vals)), 4),
                "exact_all_hits": sum(1 for v in vals if v >= 0.9999),
                "n_trials": len(vals),
                "sample_trial0_output": sample_outs.get(arm, ""),
            }
            for arm, vals in task_res.items()
        }
        print(
            f"  [{task_name:16s}] "
            + " | ".join(
                f"{arm}={summary['tasks'][task_name][arm]['mean_recall']*100:5.1f}%"
                for arm, _, _ in arm_specs
            ),
            flush=True,
        )
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt = {**(meta_payload or {}), **summary}
            checkpoint_path.write_text(json.dumps(ckpt, indent=2))

    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Honest RULER 4-Category Stress Benchmark")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--corpus", default="")
    p.add_argument("--hist-len", type=int, default=4096)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--n-per-task", type=int, default=4)
    p.add_argument("--cold-bits", type=int, default=3)
    p.add_argument("--envelope-bits", type=int, default=4)
    p.add_argument("--halo", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--dry-run-tiny", action="store_true")
    p.add_argument("--output", default="")
    args = p.parse_args(argv)

    if args.dry_run_tiny:
        from transformers import LlamaConfig, LlamaForCausalLM

        class _TinyTok:
            bos_token_id = 1
            eos_token_id = 2

            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (abs(hash(w)) % 120) for w in s.split()] or [3]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(str(i) for i in ids)

        cfg = LlamaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024,
        )
        model = LlamaForCausalLM(cfg).eval()
        tok = _TinyTok()
        tasks = build_ruler_tasks(tok, _fallback_filler_text(), hist_len=512, window_size=64, sink_tokens=4, n_per_task=1)
        res = _run_model_ruler(model, tok, tasks, device=torch.device("cpu"), block_size=16, sink_tokens=4, window_size=64, cold_bits=3, envelope_bits=4, halo=4)
        assert len(res["tasks"]) == 6
        print("DRY_RUN_RULER_OK", list(res["tasks"].keys()), flush=True)
        return 0

    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    corpus_text = Path(args.corpus).read_text(errors="ignore") if args.corpus and Path(args.corpus).exists() else _fallback_filler_text()

    t0 = time.perf_counter()
    print(f"=== Honest RULER Suite on {args.model} ({device}, hist={args.hist_len}, W={args.window_size}, n={args.n_per_task}/task) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = _load_model(args.model, device, dtype)
    tasks = build_ruler_tasks(
        tok, corpus_text,
        hist_len=args.hist_len, window_size=args.window_size, sink_tokens=4, n_per_task=args.n_per_task,
    )
    meta_payload = {
        "benchmark": "honest_ruler_4cat_stress",
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype),
        "hist_len": args.hist_len,
        "window_size": args.window_size,
        "block_size": 32,
        "cold_bits": args.cold_bits,
        "envelope_bits": args.envelope_bits,
        "halo": args.halo,
        "n_per_task": args.n_per_task,
    }
    res = _run_model_ruler(
        model, tok, tasks, device=device, block_size=32, sink_tokens=4, window_size=args.window_size, cold_bits=args.cold_bits,
        envelope_bits=args.envelope_bits, halo=args.halo,
        checkpoint_path=(Path(args.output) if args.output else None),
        meta_payload=meta_payload,
    )
    payload = {
        **meta_payload,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **res,
    }
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))
        print(f"Saved -> {out_p}", flush=True)

    del model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
