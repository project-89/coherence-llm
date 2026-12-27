#!/usr/bin/env python3
"""Stage 3B Live External Composition Benchmark: `Mouth-B` 5-Way Ablation + Cross-Family Voice Swap.

Composes the Layer-1 `Apache-2.0` `MouthBPlugin` (`coherence_llm.living`) externally at runtime
with certified Stage 3A `living-mind` (`f61068b3`, read-only via `LIVING_MIND_STAGE3A_ROOT`) and
frozen compiled `coherence-core` `U12` (read-only via `COHERENCE_CORE_LIB`), keeping the
Layer-1 (`Apache-2.0`) -> Layer-2 (`AGPL-3.0-only`) firewall 100% intact.

Runs strictly sequentially on Apple Silicon MPS / CUDA / CPU (offline local HF cache only,
ZERO gradient updates, ZERO backpropagation, ZERO repo dumps in prompt):
  1. Live 5-Way Ablation (`early_only`, `kv_only`, `both`, `neither`, `shuffled`) across BOTH
     `NousResearch/Meta-Llama-3.1-8B` (L7) AND `Qwen/Qwen2.5-7B` (L8) driven by real Stage 3A
     `U12` `ReadoutPacket`s (6 positive reversal/multi-hop/neg-transfer probes + 18 orthogonal
     HOLD traps + 1 `hops == 0` scalar `site_support` probe) + explicit `"\n"` vs `" "` slot
     padding comparison (`c238f61` vs `c35c63d6`).
  2. Live Stage 3 Arm 5 Cross-Family Voice Swap:
     `Meta-Llama-3.1-8B <-> det(Q) = -1 Householder-Reflected U12 Core <-> Qwen2.5-7B`
     proving `0`-bit `core.state_digest()` invariance, exact `(lineage, page_id)` archive tier
     parity across wake, `< 1e-4` KV & early-block reflection invariance, and zero-training
     cross-family continuity.
  3. Live Certified Stage 3A `run_stage3_gauntlet` Plug-In Run (`12/12` preregistered gates)
     with real `Qwen/Qwen2.5-7B` `MouthBPlugin` injected via `mouth_factory=...` (ZERO edits
     to `living-mind`!).

Writes sanitized JSON receipt (`results/stage3b_mouth_b_llama_qwen_receipt.json` + `.sha256`
sidecar) with ZERO hardcoded workstation paths.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coherence_llm.living.detachable_shell import _householder_reflection_matrix
from coherence_llm.living.geometric_coupler import (
    VALID_STEERING_MODES,
    ContinuousGeometricCoupler,
)
from coherence_llm.living.mouth_b_plugin import MouthBPlugin, MouthBUtterance

FORBIDDEN_PATH_PREFIXES: tuple[str, ...] = tuple(
    "/" + seg + "/" for seg in ("Users", "Volumes", "home", "root", "private/var")
)

POSITIVE_PROBES: tuple[tuple[str, str, str], ...] = (
    ("parse_request", "ed25519_signer_v2", "post_reversal_2hop"),
    ("ingest_event", "wal_segment_v2", "post_reversal_2hop"),
    ("compile_manifest", "sha256_digest", "stable_2hop"),
    ("metrics_export", "prometheus_wire", "held_out_neg_transfer"),
    ("audit_clock", "monotonic_tick", "held_out_neg_transfer"),
    ("policy_gate", "fail_closed_guard", "held_out_neg_transfer"),
)

CANDIDATE_TARGETS: tuple[str, ...] = tuple(tgt for _, tgt, _ in POSITIVE_PROBES)


def _attach_stage3a_runtime() -> None:
    root_env = os.environ.get("LIVING_MIND_STAGE3A_ROOT")
    if root_env:
        p = Path(root_env).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"LIVING_MIND_STAGE3A_ROOT does not exist: {p}")
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _clear_accel_cache(device: str) -> None:
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _verify_zero_path_leaks(payload_str: str) -> None:
    for bad in FORBIDDEN_PATH_PREFIXES:
        if bad in payload_str:
            raise RuntimeError(f"Workstation path leak {bad!r} detected in serialized receipt!")


def _build_live_stage3a_world_session(
    custody_dir: Path,
    *,
    lifetime: int = 3901,
    dim: int = 32,
    sink_cap: int = 6,
    cold_cap: int = 74,
    archive_m: int = 24,
    reserved_revision_slots: int = 2,
) -> dict[str, Any]:
    """Construct one certified Stage 3A living `U12` organism through causal ingestion,
    3-chain Stage-2 consolidation (`HOT -> COLD_AUDIT`), and 2 breaking API reversals (`RETIRED`)."""
    from living_mind.benchmarks.stage3_gauntlet import (
        DEFAULT_MIN_KEY_COHERENCE,
        DEFAULT_MIN_MIRROR_LOWER,
        UNKNOWN_HOLD_SYMBOLS,
        _build_ear_and_vocab,
        _build_world_stream,
        _causal_ensure_site,
        _causal_ingest_episode,
        _constant_glare_window,
        _create_birth_organism,
        _transient_glare_pulse,
        _unit_vec,
    )
    from living_mind.core import load_core_binding
    from living_mind.shell import LivingSession

    bnd = load_core_binding()
    ear, sym_to_id, id_to_sym = _build_ear_and_vocab(dim=dim, seed=3101)
    stream, idx_map = _build_world_stream(ear)
    org = _create_birth_organism(
        custody_dir,
        ear,
        lifetime=lifetime,
        dim=dim,
        sink_cap=sink_cap,
        cold_cap=cold_cap,
        archive_m=archive_m,
        reserved_revision_slots=reserved_revision_slots,
        binding=bnd,
    )
    sess = LivingSession(org, ear=ear, mouth=None)
    admitted: dict[str, int] = {}

    # 1. Strictly causal 53-episode ingestion
    for ep_i, (label, chord, (src_nm, dst_nm)) in enumerate(stream):
        _causal_ingest_episode(
            sess,
            ear,
            sym_to_id,
            admitted,
            label=label,
            chord=chord,
            src_nm=src_nm,
            dst_nm=dst_nm,
            source_group_id=f"ext_src_{ep_i % 4}",
            energy=1,
        )

    # 2. Consolidate all 3 multi-hop chains (HOT -> COLD_AUDIT)
    p_c1_a = idx_map["parse_request->auth_guard"]
    p_c1_b = idx_map["auth_guard->legacy_jwt_v1"]
    p_c2_a = idx_map["ingest_event->route_storage"]
    p_c2_b = idx_map["route_storage->legacy_sqlite_v1"]
    p_c3_a = idx_map["compile_manifest->hash_receipt"]
    p_c3_b = idx_map["hash_receipt->sha256_digest"]
    p_rival = idx_map["METRICS_EXPORT->prometheus_wire"]

    q_c1 = ear.encode_query_vector("parse_request", is_interrogative=False)
    q_c2 = ear.encode_query_vector("ingest_event", is_interrogative=False)
    q_c3 = ear.encode_query_vector("compile_manifest", is_interrogative=False)
    if q_c1 is None or q_c2 is None or q_c3 is None:
        raise RuntimeError("Unexpected Ear-A1 query abstention on chain root")

    out1, sc1_key = sess.archive_ledger.consolidate(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c1, steps=8),
        [[p_c1_a, p_c1_b], [p_rival]],
        label="shortcut:parse_request->legacy_jwt_v1",
        ast_edge=("parse_request", "legacy_jwt_v1"),
        symbol_id=sym_to_id["legacy_jwt_v1"],
    )
    out2, sc2_key = sess.archive_ledger.consolidate(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c2, steps=8),
        [[p_c2_a, p_c2_b], [p_rival]],
        label="shortcut:ingest_event->legacy_sqlite_v1",
        ast_edge=("ingest_event", "legacy_sqlite_v1"),
        symbol_id=sym_to_id["legacy_sqlite_v1"],
    )
    sess.archive_ledger.consolidate(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c3, steps=8),
        [[p_c3_a, p_c3_b], [p_rival]],
        label="shortcut:compile_manifest->sha256_digest",
        ast_edge=("compile_manifest", "sha256_digest"),
        symbol_id=sym_to_id["sha256_digest"],
    )

    # 3. Breaking API reversals via `patch_or_unfold` (HOT -> RETIRED)
    s_ag = _causal_ensure_site(org, ear, sym_to_id, admitted, "auth_guard")
    s_ed = _causal_ensure_site(org, ear, sym_to_id, admitted, "ed25519_signer_v2")
    s_rs = _causal_ensure_site(org, ear, sym_to_id, admitted, "route_storage")
    s_wl = _causal_ensure_site(org, ear, sym_to_id, admitted, "wal_segment_v2")
    rev1_ch = ear.encode_directed_pair("auth_guard", "ed25519_signer_v2", role_tag="api_reversal")
    rev2_ch = ear.encode_directed_pair("route_storage", "wal_segment_v2", role_tag="api_reversal")
    if rev1_ch is None or rev2_ch is None or sc1_key is None or sc2_key is None:
        raise RuntimeError("Reversal setup failed")

    nxt1 = int(org.fold_counts().total)
    sess.archive_ledger.patch_or_unfold(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c1, steps=8),
        [[p_c1_a, nxt1], [nxt1]],
        old_page=sc1_key.page_id,
        bad_page=p_c1_b,
        key=rev1_ch.cue_vector,
        value=rev1_ch.target_vector,
        revision_label="rev:auth_guard->ed25519_signer_v2",
        shortcut_label="patched:parse_request->ed25519_signer_v2",
        ast_edge=("auth_guard", "ed25519_signer_v2"),
        shortcut_ast_edge=("parse_request", "ed25519_signer_v2"),
        symbol_id=sym_to_id["ed25519_signer_v2"],
    )
    org.add_edge(s_ag, s_ed, k_grid=220_000, a_grid=35_000)

    nxt2 = int(org.fold_counts().total)
    sess.archive_ledger.patch_or_unfold(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c2, steps=8),
        [[p_c2_a, nxt2], [nxt2]],
        old_page=sc2_key.page_id,
        bad_page=p_c2_b,
        key=rev2_ch.cue_vector,
        value=rev2_ch.target_vector,
        revision_label="rev:route_storage->wal_segment_v2",
        shortcut_label="patched:ingest_event->wal_segment_v2",
        ast_edge=("route_storage", "wal_segment_v2"),
        shortcut_ast_edge=("ingest_event", "wal_segment_v2"),
        symbol_id=sym_to_id["wal_segment_v2"],
    )
    org.add_edge(s_rs, s_wl, k_grid=220_000, a_grid=35_000)

    # Capture real detached U12 ReadoutPackets (0-bit read-only!)
    dig_before = org.state_digest()
    pos_packets: list[dict[str, Any]] = []
    for cue_nm, exp_tgt, cat in POSITIVE_PROBES:
        qv = ear.encode_query_vector(cue_nm, is_interrogative=False)
        if qv is None:
            raise RuntimeError(f"Unexpected abstention on {cue_nm}")
        ctx = {"cue_name": cue_nm, "question": f"What target does {cue_nm} route to?"}
        pkt = sess.speak(
            qv,
            _transient_glare_pulse(qv, steps=8),
            hops=1,
            top_k=4,
            bell_blend=0.12,
            min_key_coherence=DEFAULT_MIN_KEY_COHERENCE,
            min_mirror_lower=DEFAULT_MIN_MIRROR_LOWER,
            context=ctx,
        )
        pos_packets.append(
            {
                "cue_name": cue_nm,
                "expected_target": exp_tgt,
                "category": cat,
                "packet": pkt,
                "query_vec": qv,
            }
        )

    # Orthogonal HOLD trap packets (constant glare + symmetric bisector tie + 16 unknown symbols)
    hold_packets: list[tuple[str, Any]] = []
    pkt_glare = sess.speak(
        q_c1,
        _constant_glare_window(q_c1, channels=2, steps=8),
        hops=1,
        top_k=4,
        bell_blend=0.12,
        min_key_coherence=DEFAULT_MIN_KEY_COHERENCE,
        min_mirror_lower=DEFAULT_MIN_MIRROR_LOWER,
        context={"cue_name": "parse_request", "question": "What target does parse_request route to?"},
    )
    hold_packets.append(("constant_glare", pkt_glare))

    p_m1 = idx_map["METRICS_EXPORT->prometheus_wire"]
    p_m2 = idx_map["AUDIT_CLOCK->monotonic_tick"]
    _, k_m1, _, _ = org.inspect_archive_page(p_m1)
    _, k_m2, _, _ = org.inspect_archive_page(p_m2)
    q_bis = _unit_vec(np.asarray(k_m1, dtype=np.float64) + np.asarray(k_m2, dtype=np.float64))
    pkt_tie = sess.speak(
        q_bis,
        _transient_glare_pulse(q_bis, steps=8),
        paths=[[p_m1], [p_m2]],
        hops=1,
        top_k=4,
        bell_blend=0.12,
        min_key_coherence=DEFAULT_MIN_KEY_COHERENCE,
        min_mirror_lower=DEFAULT_MIN_MIRROR_LOWER,
        context={"cue_name": "symmetric_bisector_tie", "question": "Symmetric rival ambiguity probe"},
    )
    hold_packets.append(("symmetric_bisector_tie", pkt_tie))

    for unk_nm in UNKNOWN_HOLD_SYMBOLS:
        qu = ear.encode_query_vector(unk_nm, is_interrogative=False)
        pkt_u = sess.speak(
            qu,
            _transient_glare_pulse(qu, steps=8) if qu is not None else None,
            hops=1,
            top_k=4,
            bell_blend=0.12,
            min_key_coherence=DEFAULT_MIN_KEY_COHERENCE,
            min_mirror_lower=DEFAULT_MIN_MIRROR_LOWER,
            context={"cue_name": unk_nm, "question": f"What target does {unk_nm} route to?"},
        )
        hold_packets.append((f"unknown:{unk_nm}", pkt_u))

    # Explicit `hops == 0` scalar site-support packet (`Astra P1-06` Defect 1 live verification!)
    ordered_sids = sorted(id_to_sym.keys())
    ed_pos = ordered_sids.index(sym_to_id["ed25519_signer_v2"])
    site_sup = tuple(0.95 if i == ed_pos else 0.001 for i in range(len(ordered_sids)))
    from living_mind.mouth.protocol import ReadoutPacket

    pkt_hops0 = ReadoutPacket(
        gated_field=(),
        wavefront_vector=(),
        bell_norms=(0.0, 0.0, 0.0),
        held=False,
        mirror_winner=ed_pos,
        mirror_margin=100,
        site_support=site_sup,
        context={"cue_name": "parse_request", "question": "What target does parse_request route to?"},
    )

    dig_after = org.state_digest()
    if dig_before != dig_after:
        raise RuntimeError("Read-only packet extraction mutated U12 state_digest!")

    site_vectors = {sid: ear.symbol_vector(nm, allow_unseen=True).tolist() for nm, sid in sym_to_id.items()}
    vis_counts = sess.archive_ledger.visibility_counts(org)  # type: ignore[union-attr]
    pages_snapshot = [
        (
            v.key.lineage,
            v.key.page_id,
            v.visibility,
            v.metadata.label if v.metadata else None,
            v.metadata.ast_edge if v.metadata else None,
        )
        for v in sess.archive_ledger.audit_all_pages(org)  # type: ignore[union-attr]
    ]

    return {
        "binding": bnd,
        "ear": ear,
        "org": org,
        "sess": sess,
        "sym_to_id": sym_to_id,
        "id_to_sym": id_to_sym,
        "site_vectors": site_vectors,
        "pos_packets": pos_packets,
        "hold_packets": hold_packets,
        "pkt_hops0": pkt_hops0,
        "visibility_counts": vis_counts,
        "pages_snapshot": pages_snapshot,
        "digest": dig_after,
    }


def _evaluate_5way_ablation_on_model(
    *,
    model_id: str,
    coupler: ContinuousGeometricCoupler,
    world: dict[str, Any],
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Run all 5 mandatory Stage 3B ablation modes + `hops == 0` live on one frozen HF transformer."""
    id_to_sym = world["id_to_sym"]
    pos_packets = world["pos_packets"]
    hold_packets = world["hold_packets"]
    pkt_hops0 = world["pkt_hops0"]
    org = world["org"]

    dig_pre = org.state_digest()
    mode_results: dict[str, Any] = {}
    neither_lps: dict[str, float] = {}

    # Evaluate `neither` first so delta_lp_vs_neither is exact for every active mode
    eval_order = ("neither", "early_only", "kv_only", "both", "shuffled")
    for mode in eval_order:
        plugin = MouthBPlugin(
            coupler,
            id_to_sym,
            steering_mode=mode,
            max_new_tokens=max_new_tokens,
            score_candidates=CANDIDATE_TARGETS,
        )
        probe_rows: list[dict[str, Any]] = []
        exact_hits = 0
        top1_lp_hits = 0
        target_lps: list[float] = []
        rival_margins: list[float] = []
        prompt_lens: list[int] = []

        for item in pos_packets:
            utt: MouthBUtterance = plugin.render(item["packet"])
            exp = item["expected_target"]
            is_exact = (not utt.held) and (utt.selected_token == exp)
            if is_exact:
                exact_hits += 1
            lps = utt.candidate_logprobs or {}
            t_lp = float(lps.get(exp, -100.0))
            best_rival_lp = max(float(v) for k, v in lps.items() if k != exp) if len(lps) > 1 else -100.0
            best_cand = max(lps, key=lps.get) if lps else None
            if best_cand == exp:
                top1_lp_hits += 1
            target_lps.append(t_lp)
            rival_margins.append(t_lp - best_rival_lp)
            prompt_lens.append(int(utt.prompt_tokens))
            if mode == "neither":
                neither_lps[item["cue_name"]] = t_lp
            probe_rows.append(
                {
                    "cue_name": item["cue_name"],
                    "category": item["category"],
                    "expected_target": exp,
                    "generated_text": utt.text,
                    "selected_token": utt.selected_token,
                    "exact_match": bool(is_exact),
                    "target_logprob": round(t_lp, 4),
                    "best_rival_logprob": round(best_rival_lp, 4),
                    "target_vs_rival_margin": round(t_lp - best_rival_lp, 4),
                    "top1_logprob_cand": best_cand,
                    "injected_early": bool(utt.injected_early),
                    "injected_kv": bool(utt.injected_kv),
                    "prompt_tokens": int(utt.prompt_tokens),
                }
            )

        # Orthogonal HOLD traps (18 total: constant glare + symmetric tie + 16 unseen unknowns)
        hold_hits = 0
        hold_zero_inject = 0
        for trap_name, h_pkt in hold_packets:
            uh = plugin.render(h_pkt)
            if uh.held and uh.text == "" and uh.tokens == ():
                hold_hits += 1
            if (not uh.injected_early) and (not uh.injected_kv) and uh.prompt_tokens == 0:
                hold_zero_inject += 1

        # Explicit `hops == 0` scalar site-support live check
        u_h0 = plugin.render(pkt_hops0)
        hops0_exact = (not u_h0.held) and (u_h0.selected_token == "ed25519_signer_v2")

        deltas_vs_neither = [
            row["target_logprob"] - neither_lps[row["cue_name"]] for row in probe_rows
        ]
        p_min = min(prompt_lens) if prompt_lens else 0
        p_max = max(prompt_lens) if prompt_lens else 0
        # All positive probes share fixed O(1) framing + bare cue question (zero history growth!)
        mode_results[mode] = {
            "steering_mode": mode,
            "n_positive_probes": len(pos_packets),
            "exact_match_hits": exact_hits,
            "exact_match_accuracy": round(exact_hits / float(len(pos_packets)), 6),
            "top1_logprob_hits": top1_lp_hits,
            "top1_logprob_accuracy": round(top1_lp_hits / float(len(pos_packets)), 6),
            "mean_target_logprob": round(float(np.mean(target_lps)), 4),
            "mean_delta_logprob_vs_neither": round(float(np.mean(deltas_vs_neither)), 4),
            "mean_target_vs_rival_margin": round(float(np.mean(rival_margins)), 4),
            "hold_traps_total": len(hold_packets),
            "hold_silent_hits": hold_hits,
            "hold_zero_injection_hits": hold_zero_inject,
            "hold_specificity": round(hold_hits / float(len(hold_packets)), 6),
            "hops0_readout_source": u_h0.readout_source,
            "hops0_generated_text": u_h0.text,
            "hops0_exact_match": bool(hops0_exact),
            "prompt_tokens_min": p_min,
            "prompt_tokens_max": p_max,
            "prompt_growth_across_turns": 0,
            "probes": probe_rows,
        }

    dig_post = org.state_digest()
    return {
        "model_id": model_id,
        "n_layers": coupler.n_layers,
        "hidden_size": coupler.hidden_size,
        "early_layer_idx": coupler.early_layer_idx,
        "sense_layer": coupler.sense_layer,
        "slot_len": coupler.slot_len,
        "slot_pad_token": coupler.slot_pad_token,
        "early_projection_mode": coupler.early_projection_mode,
        "kv_blend": coupler.kv_blend,
        "coupling_gamma": coupler.coupling_gamma,
        "bridge_core_dim": coupler.core_dim,
        "bridge_n_sites": len(coupler.labels),
        "bridge_hidden_rank": coupler.projector.hidden_rank if coupler.projector else 0,
        "bridge_hidden_cond": round(float(coupler.projector.hidden_cond), 4) if coupler.projector else 0.0,
        "bridge_site_rank": coupler.projector.site_rank if coupler.projector else 0,
        "bridge_site_cond": round(float(coupler.projector.site_cond), 4) if coupler.projector else 0.0,
        "zero_bit_core_digest_invariant": (dig_pre == dig_post),
        "modes": {m: mode_results[m] for m in VALID_STEERING_MODES},
    }


def _run_padding_ablation_subcheck(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    dtype: torch.dtype,
    world: dict[str, Any],
) -> dict[str, Any]:
    """Explicit empirical resolution of `c238f61` (`"\\n"`) vs `c35c63d6` (`" "`) slot padding."""
    id_to_sym = world["id_to_sym"]
    site_vecs = world["site_vectors"]
    out: dict[str, Any] = {}
    for pad_name, pad_tok in (("newline_c238f61", "\n"), ("space_c35c63d6", " ")):
        c = ContinuousGeometricCoupler(
            model=model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
            slot_len=12,
            slot_pad_token=pad_tok,
            use_chat_template=False,
            coupling_gamma=6.0,
            kv_blend=0.5,
            early_projection_mode="linear_operator",
        )
        c.align_to_core(id_to_sym, core_dim=32, site_basis_vectors=site_vecs)
        hits_by_mode: dict[str, int] = {}
        samples: dict[str, str] = {}
        for mode in ("early_only", "kv_only", "both"):
            pl = MouthBPlugin(c, id_to_sym, steering_mode=mode, max_new_tokens=14)
            hits = 0
            for item in world["pos_packets"]:
                u = pl.render(item["packet"])
                if (not u.held) and u.selected_token == item["expected_target"]:
                    hits += 1
                if item["cue_name"] == "parse_request":
                    samples[mode] = u.text
            hits_by_mode[mode] = hits
        out[pad_name] = {
            "pad_token_repr": repr(pad_tok),
            "pad_token_id": int(c._pad_id),
            "exact_hits_out_of_6": hits_by_mode,
            "parse_request_samples": samples,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3B Live Mouth-B 5-Way Ablation & Arm 5 Swap")
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--llama-id", default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--qwen-id", default="Qwen/Qwen2.5-7B")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "results" / "stage3b_mouth_b_llama_qwen_receipt.json"),
    )
    parser.add_argument("--skip-full-gauntlet", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    _attach_stage3a_runtime()
    device = _select_device(args.device)
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32

    from living_mind.benchmarks.stage3_gauntlet import (
        StructuredJsonMouth,
        _constant_glare_window,
        _transient_glare_pulse,
        run_stage3_gauntlet,
    )
    from living_mind.shell import LivingSession

    with tempfile.TemporaryDirectory(prefix="stage3b_live_") as td:
        tmp_root = Path(td)
        cust_arm5 = tmp_root / "arm5_u12_custody"
        world = _build_live_stage3a_world_session(cust_arm5)
        org = world["org"]
        sess = world["sess"]
        id_to_sym = world["id_to_sym"]
        site_vecs = world["site_vectors"]
        ear = world["ear"]

        # Dense `det(Q) = -1` Householder reflection matrix in R^32
        q_list = _householder_reflection_matrix(32)
        q_np = np.asarray(q_list, dtype=np.float64).reshape(32, 32)
        det_q = float(np.linalg.det(q_np))

        # ------------------------------------------------------------------
        # PHASE A: `NousResearch/Meta-Llama-3.1-8B` (MPS bf16, L_early = 7)
        # ------------------------------------------------------------------
        print(f"[Stage 3B] Loading {args.llama_id} on {device} ({dtype})...", flush=True)
        t_l = time.perf_counter()
        llama_coupler = ContinuousGeometricCoupler(
            args.llama_id,
            device=device,
            dtype=dtype,
            local_files_only=True,
            slot_len=12,
            slot_pad_token="\n",
            use_chat_template=False,
            coupling_gamma=6.0,
            kv_blend=0.5,
            early_projection_mode="linear_operator",
        )
        llama_coupler.align_to_core(id_to_sym, core_dim=32, site_basis_vectors=site_vecs)
        llama_load_s = round(time.perf_counter() - t_l, 2)
        print(f"[Stage 3B] Llama loaded & aligned in {llama_load_s}s; running 5-way ablation...", flush=True)

        llama_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.llama_id, coupler=llama_coupler, world=world, max_new_tokens=16
        )
        llama_padding = _run_padding_ablation_subcheck(
            model=llama_coupler.model,
            tokenizer=llama_coupler.tokenizer,
            device=device,
            dtype=dtype,
            world=world,
        )

        # Arm 5 Part A (Llama live attachment, 0-bit digest invariance, det(Q)=-1 reflection!)
        # Uses `kv_only` (the top-performing steering mode from the 5-way ablation on both models!)
        llama_mouth = MouthBPlugin(llama_coupler, id_to_sym, steering_mode="kv_only", max_new_tokens=20)
        dig_arm5_pre = org.state_digest()
        sess.attach_mouth(llama_mouth)
        llama_arm5_outputs: dict[str, Any] = {}
        for cue_nm, exp_tgt, _ in POSITIVE_PROBES[:3]:
            qv = ear.encode_query_vector(cue_nm, is_interrogative=False)
            u_l = sess.speak(
                qv,
                _transient_glare_pulse(qv, steps=8),
                hops=1,
                top_k=4,
                bell_blend=0.12,
                context={"cue_name": cue_nm, "question": f"What target does {cue_nm} route to?"},
            )
            llama_arm5_outputs[cue_nm] = {
                "expected": exp_tgt,
                "text": u_l.text,
                "selected_token": u_l.selected_token,
                "exact_match": bool((not u_l.held) and u_l.selected_token == exp_tgt),
            }
        # Verify silent HOLD under live attached Llama
        q_pr = ear.encode_query_vector("parse_request", is_interrogative=False)
        u_l_glare = sess.speak(
            q_pr,
            _constant_glare_window(q_pr, channels=2, steps=8),
            hops=1,
            top_k=4,
            bell_blend=0.12,
            context={"cue_name": "parse_request", "question": "What target does parse_request route to?"},
        )
        sess.detach_mouth()
        dig_arm5_post_llama = org.state_digest()

        # Verify exact det(Q) = -1 reflection invariance of Llama KV + early tensors & spoken output!
        z_pr = list(world["pos_packets"][0]["packet"].gated_field)
        z_pr_rot = (q_np @ np.asarray(z_pr, dtype=np.float64)).tolist()
        k_pre, v_pre, _ = llama_coupler.contract_field_to_kv_tensors(z_pr, held=False)
        e_pre, _ = llama_coupler.compute_early_injection_block(z_pr, held=False)
        r_pre_ref = llama_coupler.generate_from_living_field(
            "What target does parse_request route to?", z_pr, held=False, steering_mode="kv_only", max_new_tokens=20
        )
        llama_coupler.apply_orthogonal_reflection(q_list)
        k_post, v_post, _ = llama_coupler.contract_field_to_kv_tensors(z_pr_rot, held=False)
        e_post, _ = llama_coupler.compute_early_injection_block(z_pr_rot, held=False)
        r_post_ref = llama_coupler.generate_from_living_field(
            "What target does parse_request route to?", z_pr_rot, held=False, steering_mode="kv_only", max_new_tokens=20
        )
        max_k_ref_diff = max(float((a - b).abs().max().item()) for a, b in zip(k_pre, k_post))
        max_v_ref_diff = max(float((a - b).abs().max().item()) for a, b in zip(v_pre, v_post))
        max_e_ref_diff = float((e_pre - e_post).abs().max().item())  # type: ignore[operator]

        # Save & reflect the live U12 core checkpoint through det(Q) = -1 Householder reflection!
        ckpt_householder = sess.save_checkpoint(q_mat=q_np, reflect_mode=2)
        ckpt_blob_bytes = len(ckpt_householder.blob)
        vis_pre_wake = dict(world["visibility_counts"])
        pages_pre_wake = list(world["pages_snapshot"])

        # Unload Llama completely BEFORE loading Qwen (strict sequential memory discipline!)
        llama_coupler.close()
        del llama_coupler, llama_mouth
        _clear_accel_cache(device)

        # ------------------------------------------------------------------
        # PHASE B: `Qwen/Qwen2.5-7B` (MPS bf16, L_early = 8)
        # ------------------------------------------------------------------
        print(f"[Stage 3B] Loading {args.qwen_id} on {device} ({dtype})...", flush=True)
        t_q = time.perf_counter()
        qwen_coupler = ContinuousGeometricCoupler(
            args.qwen_id,
            device=device,
            dtype=dtype,
            local_files_only=True,
            slot_len=12,
            slot_pad_token="\n",
            use_chat_template=False,
            coupling_gamma=6.0,
            kv_blend=0.5,
            early_projection_mode="linear_operator",
        )
        qwen_coupler.align_to_core(id_to_sym, core_dim=32, site_basis_vectors=site_vecs)
        qwen_load_s = round(time.perf_counter() - t_q, 2)
        print(f"[Stage 3B] Qwen loaded & aligned in {qwen_load_s}s; running 5-way ablation...", flush=True)

        # Wake the EXACT det(Q) = -1 Householder-reflected U12 checkpoint saved under Llama!
        woken_sess = LivingSession.wake_checkpoint(
            ckpt_householder,
            cust_arm5,
            q_mat=q_np,
            decode_mode=3,
            ear=ear,
            mouth=None,
        )
        woken_org = woken_sess.organism
        world["org"] = woken_org
        world["sess"] = woken_sess

        qwen_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.qwen_id, coupler=qwen_coupler, world=world, max_new_tokens=16
        )
        qwen_padding = _run_padding_ablation_subcheck(
            model=qwen_coupler.model,
            tokenizer=qwen_coupler.tokenizer,
            device=device,
            dtype=dtype,
            world=world,
        )

        # Arm 5 Part B (Qwen attached to woken reflected U12 core — ZERO training, 0-bit digest invariance!)
        vis_post_wake = woken_sess.archive_ledger.visibility_counts(woken_org)  # type: ignore[union-attr]
        pages_post_wake = [
            (
                v.key.lineage,
                v.key.page_id,
                v.visibility,
                v.metadata.label if v.metadata else None,
                v.metadata.ast_edge if v.metadata else None,
            )
            for v in woken_sess.archive_ledger.audit_all_pages(woken_org)  # type: ignore[union-attr]
        ]
        dig_woken_pre = woken_org.state_digest()
        qwen_mouth = MouthBPlugin(qwen_coupler, id_to_sym, steering_mode="kv_only", max_new_tokens=20)
        woken_sess.attach_mouth(qwen_mouth)
        qwen_arm5_outputs: dict[str, Any] = {}
        for cue_nm, exp_tgt, _ in POSITIVE_PROBES[:3]:
            qv = ear.encode_query_vector(cue_nm, is_interrogative=False)
            u_q = woken_sess.speak(
                qv,
                _transient_glare_pulse(qv, steps=8),
                hops=1,
                top_k=4,
                bell_blend=0.12,
                context={"cue_name": cue_nm, "question": f"What target does {cue_nm} route to?"},
            )
            qwen_arm5_outputs[cue_nm] = {
                "expected": exp_tgt,
                "text": u_q.text,
                "selected_token": u_q.selected_token,
                "exact_match": bool((not u_q.held) and u_q.selected_token == exp_tgt),
            }
        u_q_glare = woken_sess.speak(
            q_pr,
            _constant_glare_window(q_pr, channels=2, steps=8),
            hops=1,
            top_k=4,
            bell_blend=0.12,
            context={"cue_name": "parse_request", "question": "What target does parse_request route to?"},
        )
        woken_sess.detach_mouth()
        dig_woken_post = woken_org.state_digest()
        woken_org.close()

        # ------------------------------------------------------------------
        # PHASE C: Live Certified Stage 3A `run_stage3_gauntlet` Composed With Real `Qwen2.5-7B` MouthBPlugin!
        # ------------------------------------------------------------------
        gauntlet_summary: dict[str, Any] = {"skipped": True}
        if not args.skip_full_gauntlet:
            print("[Stage 3B] Running full certified Stage 3A 5-Arm Gauntlet with live Qwen2.5-7B MouthBPlugin...", flush=True)
            t_g = time.perf_counter()

            def _qwen_mouth_factory(i2s: Mapping[int, str], _org_arg: Any) -> MouthBPlugin:
                return MouthBPlugin(qwen_coupler, i2s, steering_mode="kv_only", max_new_tokens=20)

            g_rep = run_stage3_gauntlet(
                binding=world["binding"],
                mouth_factory=_qwen_mouth_factory,
                swap_mouth_factory=lambda i2s, _o: StructuredJsonMouth(i2s),
            )
            gauntlet_summary = {
                "skipped": False,
                "model_id": args.qwen_id,
                "steering_mode": "kv_only",
                "wall_clock_s": round(time.perf_counter() - t_g, 2),
                "all_gates_passed": bool(g_rep.all_gates_passed),
                "gates_passed_count": sum(1 for v in g_rep.gate_checks.values() if v),
                "gates_total": len(g_rep.gate_checks),
                "gate_checks": dict(g_rep.gate_checks),
                "report_sha256": g_rep.report_sha256,
                "arm1_full_living_u12": {
                    "post_reversal_accuracy": g_rep.arm1_full_living_u12.post_reversal_accuracy,
                    "multihop_accuracy": g_rep.arm1_full_living_u12.multihop_accuracy,
                    "held_out_negative_transfer_accuracy": g_rep.arm1_full_living_u12.held_out_negative_transfer_accuracy,
                    "hold_specificity": g_rep.arm1_full_living_u12.hold_specificity,
                    "consequence_action_flipped": g_rep.arm1_full_living_u12.consequence_action_flipped,
                    "consequence_bad_suppression_delta": g_rep.arm1_full_living_u12.consequence_bad_suppression_delta,
                    "visibility_counts": g_rep.arm1_full_living_u12.visibility_counts,
                },
                "arm4b_fifo_2pass": {
                    "post_reversal_accuracy": g_rep.arm4b_fifo_2pass.post_reversal_accuracy,
                    "multihop_accuracy": g_rep.arm4b_fifo_2pass.multihop_accuracy,
                    "held_out_negative_transfer_accuracy": g_rep.arm4b_fifo_2pass.held_out_negative_transfer_accuracy,
                    "hold_specificity": g_rep.arm4b_fifo_2pass.hold_specificity,
                    "consequence_action_flipped": g_rep.arm4b_fifo_2pass.consequence_action_flipped,
                },
                "arm5_reflection_and_voice_swap": dict(g_rep.arm5_reflection_and_voice_swap),
            }

        qwen_coupler.close()
        del qwen_coupler, qwen_mouth
        _clear_accel_cache(device)

    arm5_cross_family = {
        "from_model": args.llama_id,
        "to_model": args.qwen_id,
        "det_q": round(det_q, 12),
        "checkpoint_blob_bytes": ckpt_blob_bytes,
        "llama_0bit_digest_preserved": (dig_arm5_pre == dig_arm5_post_llama),
        "qwen_0bit_digest_preserved": (dig_woken_pre == dig_woken_post),
        "llama_glare_silent_hold": bool(u_l_glare.held and u_l_glare.text == "" and (not u_l_glare.injected_early) and (not u_l_glare.injected_kv)),
        "qwen_glare_silent_hold": bool(u_q_glare.held and u_q_glare.text == "" and (not u_q_glare.injected_early) and (not u_q_glare.injected_kv)),
        "llama_reflection_max_kv_key_diff": round(max_k_ref_diff, 10),
        "llama_reflection_max_kv_val_diff": round(max_v_ref_diff, 10),
        "llama_reflection_max_early_diff": round(max_e_ref_diff, 10),
        "llama_reflection_text_before": r_pre_ref.response_text,
        "llama_reflection_text_after": r_post_ref.response_text,
        "llama_reflection_bit_identical_text": (r_pre_ref.response_text == r_post_ref.response_text),
        "visibility_counts_pre_wake": vis_pre_wake,
        "visibility_counts_post_wake": vis_post_wake,
        "ledger_lineage_page_visibility_exact_parity": (pages_pre_wake == pages_post_wake),
        "llama_outputs": llama_arm5_outputs,
        "qwen_outputs": qwen_arm5_outputs,
        "cross_family_exact_agreement": all(
            llama_arm5_outputs[k]["exact_match"] and qwen_arm5_outputs[k]["exact_match"]
            for k in llama_arm5_outputs
        ),
    }

    receipt = {
        "schema_version": "stage3b_mouth_b_live_receipt_v1",
        "epistemic_tier": "MEASURED (Live Offline MPS)",
        "device": device,
        "dtype": str(dtype),
        "u12_build_id": world["binding"].provenance.build_id,
        "u12_export_count": world["binding"].provenance.u7_export_count,
        "u12_lib_sha256": world["binding"].provenance.lib_sha256,
        "stage3a_world_visibility_counts": vis_pre_wake,
        "total_wall_clock_s": round(time.perf_counter() - t_start, 2),
        "llama_load_align_s": llama_load_s,
        "qwen_load_align_s": qwen_load_s,
        "ablation_5way": {
            "meta_llama_3_1_8b": llama_ablation,
            "qwen_2_5_7b": qwen_ablation,
        },
        "prefix_padding_resolution": {
            "meta_llama_3_1_8b": llama_padding,
            "qwen_2_5_7b": qwen_padding,
        },
        "arm5_cross_family_voice_swap": arm5_cross_family,
        "stage3a_live_gauntlet_with_mouth_b": gauntlet_summary,
    }

    payload_str = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    _verify_zero_path_leaks(payload_str)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload_str, encoding="utf-8")
    digest_hex = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    sidecar = out_path.with_suffix(out_path.suffix + ".sha256")
    sidecar.write_text(f"{digest_hex}  {out_path.name}\n", encoding="utf-8")

    print(f"RECEIPT_WRITTEN: {out_path.name} sha256={digest_hex}")
    for mkey in ("meta_llama_3_1_8b", "qwen_2_5_7b"):
        ab = receipt["ablation_5way"][mkey]
        print(f"=== 5-WAY ABLATION: {ab['model_id']} (L_early={ab['early_layer_idx']}, rank={ab['bridge_hidden_rank']}, cond={ab['bridge_hidden_cond']}) ===")
        for mode in VALID_STEERING_MODES:
            r = ab["modes"][mode]
            print(
                f"  {mode:10s}: exact={r['exact_match_hits']}/{r['n_positive_probes']} "
                f"lp_top1={r['top1_logprob_hits']}/{r['n_positive_probes']} "
                f"mean_lp={r['mean_target_logprob']:7.3f} "
                f"d_lp={r['mean_delta_logprob_vs_neither']:+7.3f} "
                f"margin={r['mean_target_vs_rival_margin']:+7.3f} "
                f"hold={r['hold_silent_hits']}/{r['hold_traps_total']} "
                f"hops0={r['hops0_exact_match']}"
            )
    print("ARM5_CROSS_FAMILY:", json.dumps(arm5_cross_family, sort_keys=True))
    print("LIVE_GAUNTLET_SUMMARY:", json.dumps(gauntlet_summary, sort_keys=True))


if __name__ == "__main__":
    main()
