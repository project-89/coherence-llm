#!/usr/bin/env python3
"""Stage 3B Live External Composition Benchmark (R2): `Mouth-B` 5-Way Ablation + Disjoint Control + Cross-Family Voice Swap.

Composes the Layer-1 `Apache-2.0` `MouthBPlugin` (`coherence_llm.living`) externally at runtime
with certified Stage 3A `living-mind` (`f61068b3`, read-only via `LIVING_MIND_STAGE3A_ROOT`) and
frozen compiled `coherence-core` `U12` (read-only via `COHERENCE_CORE_LIB`), keeping the
Layer-1 (`Apache-2.0`) -> Layer-2 (`AGPL-3.0-only`) firewall 100% intact.

Runs strictly sequentially on Apple Silicon MPS / CUDA / CPU (offline local HF cache only,
ZERO gradient updates, ZERO backpropagation, ZERO repo dumps in prompt):
  1. Live 5-Way Ablation (`early_only`, `kv_only`, `both`, `neither`, `shuffled`) across BOTH
     `NousResearch/Meta-Llama-3.1-8B` (L7) AND `Qwen/Qwen2.5-7B` (L8) under BOTH:
     (a) `known_vocabulary_steering` (`34` known isolated vocabulary symbols, `0` cue->target
         relation pairs exposed during alignment), AND
     (b) `disjoint_unseen_symbols_control` (`22` non-evaluated vocabulary symbols ONLY — strictly
         excluding ALL `6` evaluated cues AND ALL `6` evaluated targets from BOTH alignment
         operators AND the KV bank, `P1-01`).
  2. Genuine Compiled `U12` `hops == 0` Zero-Hop Readouts (`P1-02`): ZERO synthetic packets!
     Every zero-hop probe is read directly from compiled `U12` `raw_handle.wavefront(..., hops=0)`
     (`36` admission-order site scores = `2` internal role sites filtered + `34` content sites),
     plus genuine compiled `U12` `hops == 0` constant-glare abstention (`held=True`).
  3. Live Stage 3 Arm 5 Cross-Family Voice Swap (`P2-03`):
     `Meta-Llama-3.1-8B <-> det(Q) = -1 Householder-Reflected U12 Core <-> Qwen2.5-7B`
     extracting FRESH live post-wake `ReadoutPacket`s directly from the woken reflected `U12`
     organism under Qwen2.5-7B (never reusing pre-wake packets!), proving `0`-bit
     `core.state_digest()` invariance, exact `(lineage, page_id)` archive tier parity across wake,
     `< 1e-4` KV & early-block reflection invariance, and zero-training cross-family continuity.
  4. Live Certified Stage 3A `run_stage3_gauntlet` Plug-In Run (`12/12` preregistered gates)
     with real `Qwen/Qwen2.5-7B` `MouthBPlugin` injected via `mouth_factory=...` (ZERO edits
     to `living-mind`!) and compact per-probe gauntlet render trace (`P2-04`).

Writes sanitized JSON receipt (`results/stage3b_mouth_b_llama_qwen_receipt.json` + `.sha256`
sidecar) with ZERO hardcoded workstation paths.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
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

TRACKED_STAGE3B_FILES: tuple[str, ...] = (
    "coherence_llm/living/readwrite_archive.py",
    "coherence_llm/living/detachable_shell.py",
    "coherence_llm/living/geometric_coupler.py",
    "coherence_llm/living/mouth_b_plugin.py",
    "experiments/run_stage3b_mouth_b_ablation_and_swap.py",
)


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


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _code_files_sha256() -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in TRACKED_STAGE3B_FILES:
        data = (REPO_ROOT / rel).read_bytes()
        digests[rel] = hashlib.sha256(data).hexdigest()
    return digests


def _resolve_hf_snapshot_revision(model_id: str) -> str:
    """Resolve the local HF hub snapshot revision hash (pure hex string, ZERO workstation paths)."""
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return "unknown"
    hub_dir = Path(hf_home) / "hub" / f"models--{model_id.replace('/', '--')}"
    refs_main = hub_dir / "refs" / "main"
    if refs_main.is_file():
        rev = refs_main.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    snap_dir = hub_dir / "snapshots"
    if snap_dir.is_dir():
        snaps = sorted(p.name for p in snap_dir.iterdir() if p.is_dir())
        if snaps:
            return snaps[0]
    return "unknown"


def _flatten_window(win: Any) -> tuple[list[list[float]], int]:
    """Flatten `(channels, steps, dim)` window into channel-major `(channels * steps, dim)` for `raw_handle.wavefront`."""
    n_ch = len(win)
    flat = [list(v) for ch in win for v in ch]
    return flat, n_ch


def _build_admission_map(org: Any) -> dict[int, int | None]:
    """Construct native `U12` admission-site -> symbol_id map with internal role sites mapped to `None`."""
    role_set = set(int(r) for r in getattr(org, "role_sites", ()))
    s2sym = getattr(org, "_site_to_symbol", {})
    return {
        int(s): (None if int(s) in role_set else int(s2sym[s]))
        for s in range(len(s2sym))
    }


def _extract_live_packets_from_session(
    sess: Any,
    ear: Any,
    id_to_sym: Mapping[int, str],
    sym_to_id: Mapping[str, int],
    idx_map: Mapping[str, int],
) -> dict[str, Any]:
    """Extract FRESH read-only `U12` `hops=1` packets, orthogonal `HOLD` trap packets, AND genuine
    compiled `U12` `hops == 0` site-support packets (`P1-02`, `P2-03`) with `0`-bit digest check."""
    from living_mind.benchmarks.stage3_gauntlet import (
        DEFAULT_MIN_KEY_COHERENCE,
        DEFAULT_MIN_MIRROR_LOWER,
        UNKNOWN_HOLD_SYMBOLS,
        _constant_glare_window,
        _transient_glare_pulse,
        _unit_vec,
    )
    from living_mind.mouth.protocol import ReadoutPacket

    org = sess.organism
    dig_before = org.state_digest()
    adm_map = _build_admission_map(org)
    role_sites_count = sum(1 for v in adm_map.values() if v is None)

    # 1. Live `hops == 1` positive packets
    pos_packets: list[dict[str, Any]] = []
    for cue_nm, exp_tgt, cat in POSITIVE_PROBES:
        qv = ear.encode_query_vector(cue_nm, is_interrogative=False)
        if qv is None:
            raise RuntimeError(f"Unexpected Ear-A1 abstention on {cue_nm}")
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

    # 2. Orthogonal HOLD trap packets (18 total: constant glare + symmetric bisector tie + 16 unknowns)
    hold_packets: list[tuple[str, Any]] = []
    q_c1 = ear.encode_query_vector("parse_request", is_interrogative=False)
    if q_c1 is None:
        raise RuntimeError("Unexpected abstention on parse_request")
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

    # 3. Genuine compiled `U12` `hops == 0` packets (`P1-02`: ZERO synthetic site-support arrays!)
    hops0_packets: list[dict[str, Any]] = []
    for cue_nm, exp_hops1_tgt, cat in POSITIVE_PROBES:
        qv = ear.encode_query_vector(cue_nm, is_interrogative=False)
        if qv is None:
            raise RuntimeError(f"Unexpected abstention on {cue_nm}")
        flat_q, n_ch = _flatten_window(_transient_glare_pulse(qv, steps=8))
        wave0, sup0, _ = org.raw_handle.wavefront(flat_q, channels=n_ch, hops=0)
        sup_tuple = tuple(float(v) for v in sup0)
        content_indices = [s for s in range(len(sup_tuple)) if adm_map.get(s) is not None]
        best_site = max(content_indices, key=lambda s: sup_tuple[s])
        peak_sym_id = adm_map[best_site]
        if peak_sym_id is None:
            raise RuntimeError(f"Unexpected None symbol id at content site {best_site}")
        peak_sym_name = id_to_sym[int(peak_sym_id)]
        pkt0 = ReadoutPacket(
            gated_field=(),
            wavefront_vector=(),
            bell_norms=(0.0, 0.0, 0.0),
            held=bool(wave0.held),
            mirror_winner=(None if bool(wave0.held) else int(wave0.top)),
            mirror_margin=int(wave0.sharpness),
            site_support=sup_tuple,
            context={"cue_name": cue_nm, "question": f"What target does {cue_nm} route to?"},
        )
        hops0_packets.append(
            {
                "cue_name": cue_nm,
                "category": cat,
                "hops1_expected_target": exp_hops1_tgt,
                "native_hops0_held": bool(wave0.held),
                "native_hops0_site_support_len": len(sup_tuple),
                "native_hops0_role_sites_filtered": role_sites_count,
                "native_hops0_peak_site": int(best_site),
                "native_hops0_peak_symbol": peak_sym_name,
                "native_hops0_peak_score": float(sup_tuple[best_site]),
                "packet": pkt0,
            }
        )

    # Genuine compiled `U12` `hops == 0` constant-glare HOLD packet
    flat_g, n_ch_g = _flatten_window(_constant_glare_window(q_c1, channels=2, steps=8))
    wave_g0, sup_g0, _ = org.raw_handle.wavefront(flat_g, channels=n_ch_g, hops=0)
    hops0_glare_pkt = ReadoutPacket(
        gated_field=(),
        wavefront_vector=(),
        bell_norms=(0.0, 0.0, 0.0),
        held=bool(wave_g0.held),
        mirror_winner=(None if bool(wave_g0.held) else int(wave_g0.top)),
        mirror_margin=int(wave_g0.sharpness),
        site_support=tuple(float(v) for v in sup_g0),
        context={"cue_name": "parse_request", "question": "What target does parse_request route to?"},
    )
    hops0_glare_meta = {
        "native_hops0_glare_held": bool(wave_g0.held),
        "native_hops0_glare_site_support_len": len(sup_g0),
        "native_hops0_glare_max_support": float(max(sup_g0)) if sup_g0 else 0.0,
        "packet": hops0_glare_pkt,
    }

    dig_after = org.state_digest()
    if dig_before != dig_after:
        raise RuntimeError("Read-only live packet extraction mutated U12 state_digest!")

    return {
        "admission_site_to_symbol": adm_map,
        "role_sites_count": role_sites_count,
        "pos_packets": pos_packets,
        "hold_packets": hold_packets,
        "hops0_packets": hops0_packets,
        "hops0_glare": hops0_glare_meta,
        "digest": dig_after,
    }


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
        UNKNOWN_HOLD_SYMBOLS,
        _build_ear_and_vocab,
        _build_world_stream,
        _causal_ensure_site,
        _causal_ingest_episode,
        _create_birth_organism,
        _transient_glare_pulse,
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

    _, sc1_key = sess.archive_ledger.consolidate(  # type: ignore[union-attr]
        org,
        _transient_glare_pulse(q_c1, steps=8),
        [[p_c1_a, p_c1_b], [p_rival]],
        label="shortcut:parse_request->legacy_jwt_v1",
        ast_edge=("parse_request", "legacy_jwt_v1"),
        symbol_id=sym_to_id["legacy_jwt_v1"],
    )
    _, sc2_key = sess.archive_ledger.consolidate(  # type: ignore[union-attr]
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

    packets = _extract_live_packets_from_session(sess, ear, id_to_sym, sym_to_id, idx_map)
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
        "idx_map": idx_map,
        "sym_to_id": sym_to_id,
        "id_to_sym": id_to_sym,
        "unknown_hold_symbols": list(UNKNOWN_HOLD_SYMBOLS),
        "site_vectors": site_vectors,
        "packets": packets,
        "visibility_counts": vis_counts,
        "pages_snapshot": pages_snapshot,
        "digest": packets["digest"],
    }


def _evaluate_5way_ablation_on_model(
    *,
    model_id: str,
    coupler: ContinuousGeometricCoupler,
    org: Any,
    id_to_sym: Mapping[int, str],
    packets: dict[str, Any],
    regime_name: str,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Run all 5 mandatory Stage 3B ablation modes + genuine compiled `U12` `hops == 0` live on one frozen HF model."""
    pos_packets = packets["pos_packets"]
    hold_packets = packets["hold_packets"]
    hops0_packets = packets["hops0_packets"]
    hops0_glare = packets["hops0_glare"]
    adm_map = packets["admission_site_to_symbol"]

    dig_pre = org.state_digest()
    mode_results: dict[str, Any] = {}
    neither_raw_lps: dict[str, float] = {}

    eval_order = ("neither", "early_only", "kv_only", "both", "shuffled")
    for mode in eval_order:
        plugin = MouthBPlugin(
            coupler,
            id_to_sym,
            steering_mode=mode,
            max_new_tokens=max_new_tokens,
            score_candidates=CANDIDATE_TARGETS,
            admission_site_to_symbol=adm_map,
        )
        probe_rows: list[dict[str, Any]] = []
        exact_hits = 0
        top1_lp_hits = 0
        raw_target_lps: list[float] = []
        raw_rival_margins: list[float] = []
        raw_deltas_vs_neither: list[float] = []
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
            margin_raw = t_lp - best_rival_lp
            raw_target_lps.append(t_lp)
            raw_rival_margins.append(margin_raw)
            prompt_lens.append(int(utt.prompt_tokens))
            if mode == "neither":
                neither_raw_lps[item["cue_name"]] = t_lp
            delta_raw = t_lp - neither_raw_lps[item["cue_name"]]
            raw_deltas_vs_neither.append(delta_raw)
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
                    "target_vs_rival_margin": round(margin_raw, 4),
                    "delta_logprob_vs_neither": round(delta_raw, 4),
                    "top1_logprob_cand": best_cand,
                    "injected_early": bool(utt.injected_early),
                    "injected_kv": bool(utt.injected_kv),
                    "prompt_tokens": int(utt.prompt_tokens),
                }
            )

        # Orthogonal HOLD traps (18 total: constant glare + symmetric tie + 16 unseen unknowns)
        hold_hits = 0
        hold_zero_inject = 0
        for _, h_pkt in hold_packets:
            uh = plugin.render(h_pkt)
            if uh.held and uh.text == "" and uh.tokens == ():
                hold_hits += 1
            if (not uh.injected_early) and (not uh.injected_kv) and uh.prompt_tokens == 0:
                hold_zero_inject += 1

        # Genuine compiled `U12` `hops == 0` live evaluation (`P1-02`: ZERO synthetic packets!)
        hops0_rows: list[dict[str, Any]] = []
        hops0_peak_matches = 0
        for h0_item in hops0_packets:
            u_h0 = plugin.render(h0_item["packet"])
            peak_sym = h0_item["native_hops0_peak_symbol"]
            matched_peak = (not u_h0.held) and (u_h0.selected_token == peak_sym)
            if matched_peak:
                hops0_peak_matches += 1
            hops0_rows.append(
                {
                    "cue_name": h0_item["cue_name"],
                    "native_hops0_peak_symbol": peak_sym,
                    "native_hops0_peak_score": round(float(h0_item["native_hops0_peak_score"]), 5),
                    "native_hops0_site_support_len": int(h0_item["native_hops0_site_support_len"]),
                    "role_sites_filtered": int(h0_item["native_hops0_role_sites_filtered"]),
                    "readout_source": u_h0.readout_source,
                    "held": bool(u_h0.held),
                    "generated_text": u_h0.text,
                    "selected_token": u_h0.selected_token,
                    "matches_native_hops0_peak": bool(matched_peak),
                }
            )
        u_h0_glare = plugin.render(hops0_glare["packet"])
        hops0_glare_silent = bool(
            u_h0_glare.held
            and u_h0_glare.text == ""
            and u_h0_glare.tokens == ()
            and (not u_h0_glare.injected_early)
            and (not u_h0_glare.injected_kv)
            and u_h0_glare.prompt_tokens == 0
        )

        # `Astra P2-04`: dynamic prompt growth & unrounded mean deltas before final rounding
        p_min = min(prompt_lens) if prompt_lens else 0
        p_max = max(prompt_lens) if prompt_lens else 0
        p_span = int(p_max - p_min)
        p_ratio = round(float(p_max) / float(p_min), 6) if p_min > 0 else 0.0
        mode_results[mode] = {
            "steering_mode": mode,
            "n_positive_probes": len(pos_packets),
            "exact_match_hits": exact_hits,
            "exact_match_accuracy": round(exact_hits / float(len(pos_packets)), 6),
            "top1_logprob_hits": top1_lp_hits,
            "top1_logprob_accuracy": round(top1_lp_hits / float(len(pos_packets)), 6),
            "mean_target_logprob": round(float(np.mean(raw_target_lps)), 4),
            "mean_delta_logprob_vs_neither": round(float(np.mean(raw_deltas_vs_neither)), 4),
            "mean_target_vs_rival_margin": round(float(np.mean(raw_rival_margins)), 4),
            "hold_traps_total": len(hold_packets),
            "hold_silent_hits": hold_hits,
            "hold_zero_injection_hits": hold_zero_inject,
            "hold_specificity": round(hold_hits / float(len(hold_packets)), 6),
            "hops0_genuine_probes_total": len(hops0_packets),
            "hops0_native_peak_match_hits": hops0_peak_matches,
            "hops0_native_peak_match_accuracy": round(hops0_peak_matches / float(len(hops0_packets)), 6),
            "hops0_glare_silent_hold": hops0_glare_silent,
            "hops0_probes": hops0_rows,
            "prompt_tokens_min": p_min,
            "prompt_tokens_max": p_max,
            "prompt_growth_across_turns": p_span,
            "prompt_growth_ratio": p_ratio,
            "probes": probe_rows,
        }

    dig_post = org.state_digest()
    return {
        "regime_name": regime_name,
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
        "kv_bank_size": coupler.kv_bank_size,
        "excluded_site_count": len(coupler.excluded_site_ids),
        "shuffle_permutation_len": len(coupler.shuffle_permutation),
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
    id_to_sym: Mapping[int, str],
    site_vecs: Mapping[int, Any],
    pos_packets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Explicit empirical resolution of `c238f61` (`"\\n"`) vs `c35c63d6` (`" "`) slot padding."""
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
            for item in pos_packets:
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


class _TracingMouthWrapper:
    """Thin read-only recorder wrapping `MouthBPlugin` to emit compact per-probe gauntlet traces (`P2-04`)."""

    def __init__(self, inner: MouthBPlugin, sink: list[dict[str, Any]]) -> None:
        self._inner = inner
        self._sink = sink

    def render(self, packet: Any) -> MouthBUtterance:
        utt = self._inner.render(packet)
        ctx = getattr(packet, "context", None) or {}
        self._sink.append(
            {
                "cue": str(ctx.get("cue_name", "")),
                "held": bool(utt.held),
                "readout_source": str(utt.readout_source),
                "selected_token": utt.selected_token,
                "text": utt.text,
                "injected_kv": bool(utt.injected_kv),
                "prompt_tokens": int(utt.prompt_tokens),
            }
        )
        return utt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3B R2 Live Mouth-B Ablation, Disjoint Control & Arm 5 Swap")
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

    base_commit_sha = _git_head_sha()
    code_hashes = _code_files_sha256()
    model_revisions = {
        args.llama_id: _resolve_hf_snapshot_revision(args.llama_id),
        args.qwen_id: _resolve_hf_snapshot_revision(args.qwen_id),
    }

    with tempfile.TemporaryDirectory(prefix="stage3b_live_") as td:
        tmp_root = Path(td)
        cust_arm5 = tmp_root / "arm5_u12_custody"
        world = _build_live_stage3a_world_session(cust_arm5)
        org = world["org"]
        sess = world["sess"]
        idx_map = world["idx_map"]
        sym_to_id = world["sym_to_id"]
        id_to_sym = world["id_to_sym"]
        site_vecs = world["site_vectors"]
        ear = world["ear"]
        pre_wake_packets = world["packets"]

        # `Astra P1-01`: Explicit split manifest — 34 total vocab symbols, 6 evaluated cues,
        # 6 evaluated targets, 22 strictly disjoint non-evaluated training symbols!
        eval_cue_syms = [c for c, _, _ in POSITIVE_PROBES]
        eval_tgt_syms = [t for _, t, _ in POSITIVE_PROBES]
        excluded_syms_set = set(eval_cue_syms) | set(eval_tgt_syms)
        disjoint_train_syms = sorted(nm for nm in sym_to_id if nm not in excluded_syms_set)
        disjoint_train_site_ids = [sym_to_id[nm] for nm in disjoint_train_syms]
        if len(disjoint_train_site_ids) != len(sym_to_id) - len(excluded_syms_set):
            raise RuntimeError("Disjoint split construction mismatch!")

        split_manifest = {
            "total_vocab_count": len(sym_to_id),
            "all_vocab_symbols": sorted(sym_to_id.keys()),
            "evaluated_cue_symbols": eval_cue_syms,
            "evaluated_target_symbols": eval_tgt_syms,
            "disjoint_excluded_count": len(excluded_syms_set),
            "disjoint_train_count": len(disjoint_train_syms),
            "disjoint_train_symbols": disjoint_train_syms,
            "hold_trap_unknown_symbols": list(world["unknown_hold_symbols"]),
        }

        # Dense `det(Q) = -1` Householder reflection matrix in R^32
        q_list = _householder_reflection_matrix(32)
        q_np = np.asarray(q_list, dtype=np.float64).reshape(32, 32)
        det_q = float(np.linalg.det(q_np))

        # ------------------------------------------------------------------
        # PHASE A: `NousResearch/Meta-Llama-3.1-8B` (MPS bf16, L_early = 7)
        # ------------------------------------------------------------------
        print(f"[Stage 3B-R2] Loading {args.llama_id} on {device} ({dtype})...", flush=True)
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
        print(f"[Stage 3B-R2] Llama loaded & aligned ({llama_coupler.kv_bank_size} sites) in {llama_load_s}s; running known-vocab 5-way ablation...", flush=True)

        llama_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.llama_id,
            coupler=llama_coupler,
            org=org,
            id_to_sym=id_to_sym,
            packets=pre_wake_packets,
            regime_name="known_vocabulary_steering",
            max_new_tokens=16,
        )

        # `P1-01`: True disjoint-unseen-symbols control (22 non-evaluated symbols ONLY in operators + KV bank!)
        print(f"[Stage 3B-R2] Running Llama disjoint_unseen_symbols_control (22 non-evaluated symbols ONLY)...", flush=True)
        llama_disjoint_coupler = ContinuousGeometricCoupler(
            model=llama_coupler.model,
            tokenizer=llama_coupler.tokenizer,
            device=device,
            dtype=dtype,
            slot_len=12,
            slot_pad_token="\n",
            use_chat_template=False,
            coupling_gamma=6.0,
            kv_blend=0.5,
            early_projection_mode="linear_operator",
        )
        llama_disjoint_coupler.align_to_core(
            id_to_sym,
            core_dim=32,
            site_basis_vectors=site_vecs,
            train_site_ids=disjoint_train_site_ids,
        )
        if llama_disjoint_coupler.kv_bank_size != len(disjoint_train_site_ids):
            raise RuntimeError(
                f"Disjoint KV bank leak: expected {len(disjoint_train_site_ids)}, got {llama_disjoint_coupler.kv_bank_size}"
            )
        llama_disjoint_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.llama_id,
            coupler=llama_disjoint_coupler,
            org=org,
            id_to_sym=id_to_sym,
            packets=pre_wake_packets,
            regime_name="disjoint_unseen_symbols_control",
            max_new_tokens=16,
        )
        del llama_disjoint_coupler

        llama_padding = _run_padding_ablation_subcheck(
            model=llama_coupler.model,
            tokenizer=llama_coupler.tokenizer,
            device=device,
            dtype=dtype,
            id_to_sym=id_to_sym,
            site_vecs=site_vecs,
            pos_packets=pre_wake_packets["pos_packets"],
        )

        # Arm 5 Part A (Llama live attachment, 0-bit digest invariance, det(Q)=-1 reflection!)
        llama_mouth = MouthBPlugin(
            llama_coupler,
            id_to_sym,
            steering_mode="kv_only",
            max_new_tokens=20,
            admission_site_to_symbol=pre_wake_packets["admission_site_to_symbol"],
        )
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
        z_pr = list(pre_wake_packets["pos_packets"][0]["packet"].gated_field)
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
        # PHASE B: `Qwen/Qwen2.5-7B` (MPS bf16, L_early = 8) on FRESH POST-WAKE U12!
        # ------------------------------------------------------------------
        print(f"[Stage 3B-R2] Loading {args.qwen_id} on {device} ({dtype})...", flush=True)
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
        print(f"[Stage 3B-R2] Qwen loaded & aligned ({qwen_coupler.kv_bank_size} sites) in {qwen_load_s}s; waking reflected U12 checkpoint...", flush=True)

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

        # `Astra P2-03`: Extract FRESH live post-wake packets directly from `woken_sess` (NEVER reuse pre-wake!)
        post_wake_packets = _extract_live_packets_from_session(
            woken_sess, ear, id_to_sym, sym_to_id, idx_map
        )
        max_woken_vs_prewake_field_diff = max(
            max(
                abs(float(a) - float(b))
                for a, b in zip(pre_it["packet"].gated_field, post_it["packet"].gated_field)
            )
            for pre_it, post_it in zip(pre_wake_packets["pos_packets"], post_wake_packets["pos_packets"])
        )
        max_woken_vs_prewake_hops0_diff = max(
            max(
                abs(float(a) - float(b))
                for a, b in zip(pre_it["packet"].site_support, post_it["packet"].site_support)
            )
            for pre_it, post_it in zip(pre_wake_packets["hops0_packets"], post_wake_packets["hops0_packets"])
        )

        print(f"[Stage 3B-R2] Fresh post-wake reads extracted (field_diff={max_woken_vs_prewake_field_diff:.3e}, hops0_diff={max_woken_vs_prewake_hops0_diff:.3e}); running Qwen known-vocab 5-way ablation...", flush=True)
        qwen_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.qwen_id,
            coupler=qwen_coupler,
            org=woken_org,
            id_to_sym=id_to_sym,
            packets=post_wake_packets,
            regime_name="known_vocabulary_steering",
            max_new_tokens=16,
        )

        # `P1-01`: True disjoint-unseen-symbols control on Qwen2.5-7B (22 non-evaluated symbols ONLY!)
        print(f"[Stage 3B-R2] Running Qwen disjoint_unseen_symbols_control (22 non-evaluated symbols ONLY)...", flush=True)
        qwen_disjoint_coupler = ContinuousGeometricCoupler(
            model=qwen_coupler.model,
            tokenizer=qwen_coupler.tokenizer,
            device=device,
            dtype=dtype,
            slot_len=12,
            slot_pad_token="\n",
            use_chat_template=False,
            coupling_gamma=6.0,
            kv_blend=0.5,
            early_projection_mode="linear_operator",
        )
        qwen_disjoint_coupler.align_to_core(
            id_to_sym,
            core_dim=32,
            site_basis_vectors=site_vecs,
            train_site_ids=disjoint_train_site_ids,
        )
        if qwen_disjoint_coupler.kv_bank_size != len(disjoint_train_site_ids):
            raise RuntimeError(
                f"Qwen disjoint KV bank leak: expected {len(disjoint_train_site_ids)}, got {qwen_disjoint_coupler.kv_bank_size}"
            )
        qwen_disjoint_ablation = _evaluate_5way_ablation_on_model(
            model_id=args.qwen_id,
            coupler=qwen_disjoint_coupler,
            org=woken_org,
            id_to_sym=id_to_sym,
            packets=post_wake_packets,
            regime_name="disjoint_unseen_symbols_control",
            max_new_tokens=16,
        )
        del qwen_disjoint_coupler

        qwen_padding = _run_padding_ablation_subcheck(
            model=qwen_coupler.model,
            tokenizer=qwen_coupler.tokenizer,
            device=device,
            dtype=dtype,
            id_to_sym=id_to_sym,
            site_vecs=site_vecs,
            pos_packets=post_wake_packets["pos_packets"],
        )

        # Arm 5 Part B (Qwen attached to woken reflected U12 core — fresh live reads, ZERO training!)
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
        qwen_mouth = MouthBPlugin(
            qwen_coupler,
            id_to_sym,
            steering_mode="kv_only",
            max_new_tokens=20,
            admission_site_to_symbol=post_wake_packets["admission_site_to_symbol"],
        )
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
        # PHASE C: Live Certified Stage 3A `run_stage3_gauntlet` With Real `Qwen2.5-7B` MouthBPlugin!
        # ------------------------------------------------------------------
        gauntlet_summary: dict[str, Any] = {"skipped": True}
        if not args.skip_full_gauntlet:
            print("[Stage 3B-R2] Running full certified Stage 3A 5-Arm Gauntlet with live Qwen2.5-7B MouthBPlugin...", flush=True)
            t_g = time.perf_counter()
            gauntlet_trace: list[dict[str, Any]] = []

            def _qwen_mouth_factory(i2s: Mapping[int, str], org_arg: Any) -> _TracingMouthWrapper:
                adm = _build_admission_map(org_arg) if org_arg is not None else None
                inner = MouthBPlugin(
                    qwen_coupler,
                    i2s,
                    steering_mode="kv_only",
                    max_new_tokens=20,
                    admission_site_to_symbol=adm,
                )
                return _TracingMouthWrapper(inner, gauntlet_trace)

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
                "per_probe_gauntlet_trace_count": len(gauntlet_trace),
                "per_probe_gauntlet_trace": gauntlet_trace,
            }

        qwen_coupler.close()
        del qwen_coupler, qwen_mouth
        _clear_accel_cache(device)

    arm5_cross_family = {
        "from_model": args.llama_id,
        "to_model": args.qwen_id,
        "det_q": round(det_q, 12),
        "checkpoint_blob_bytes": ckpt_blob_bytes,
        "fresh_post_wake_reads_executed": True,
        "max_woken_vs_prewake_field_diff": round(float(max_woken_vs_prewake_field_diff), 12),
        "max_woken_vs_prewake_hops0_diff": round(float(max_woken_vs_prewake_hops0_diff), 12),
        "llama_0bit_digest_preserved": (dig_arm5_pre == dig_arm5_post_llama),
        "qwen_0bit_digest_preserved": (dig_woken_pre == dig_woken_post),
        "llama_glare_silent_hold": bool(
            u_l_glare.held and u_l_glare.text == "" and (not u_l_glare.injected_early) and (not u_l_glare.injected_kv)
        ),
        "qwen_glare_silent_hold": bool(
            u_q_glare.held and u_q_glare.text == "" and (not u_q_glare.injected_early) and (not u_q_glare.injected_kv)
        ),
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
        "schema_version": "stage3b_mouth_b_live_receipt_v2",
        "epistemic_tier": "MEASURED (Live Offline MPS)",
        "provenance": {
            "base_commit_sha": base_commit_sha,
            "code_files_sha256": code_hashes,
            "model_revisions": model_revisions,
            "u12_build_id": world["binding"].provenance.build_id,
            "u12_export_count": world["binding"].provenance.u7_export_count,
            "u12_lib_sha256": world["binding"].provenance.lib_sha256,
        },
        "vocabulary_policy": {
            "known_vocabulary_steering": (
                "Aligns all 34 known isolated single-symbol prototypes into the frozen LLM's subspace "
                "and KV bank with ZERO cue->target relation pairs, ZERO graph edges, and ZERO gradient "
                "updates. Tests whether continuous living U12 fields steer a frozen decoder to voice "
                "reversals, multi-hop shortcuts, and abstentions over a known vocabulary."
            ),
            "disjoint_unseen_symbols_control": (
                "Strictly excludes ALL 6 evaluated cue symbols AND ALL 6 evaluated target symbols from "
                "BOTH alignment operators (M_sense_pinv, M_early) AND the KV bank (22 non-evaluated "
                "symbols only). Tests honestly what happens when queried target symbols were never "
                "registered in the decoder's geometric vocabulary bank."
            ),
            "hops0_policy": (
                "ZERO synthetic site_support arrays: every hops==0 probe is extracted live from compiled "
                "U12 raw_handle.wavefront(..., hops=0) (36 admission-order entries = 2 filtered internal "
                "role sites + 34 content sites) plus genuine U12 hops==0 constant-glare abstention."
            ),
        },
        "split_manifest": split_manifest,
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
            "known_vocabulary_steering": {
                "meta_llama_3_1_8b": llama_ablation,
                "qwen_2_5_7b": qwen_ablation,
            },
            "disjoint_unseen_symbols_control": {
                "meta_llama_3_1_8b": llama_disjoint_ablation,
                "qwen_2_5_7b": qwen_disjoint_ablation,
            },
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
    for regime in ("known_vocabulary_steering", "disjoint_unseen_symbols_control"):
        print(f"\n################ REGIME: {regime} ################")
        for mkey in ("meta_llama_3_1_8b", "qwen_2_5_7b"):
            ab = receipt["ablation_5way"][regime][mkey]
            print(
                f"=== 5-WAY ABLATION [{regime}]: {ab['model_id']} "
                f"(L_early={ab['early_layer_idx']}, kv_bank={ab['kv_bank_size']}, excl={ab['excluded_site_count']}, "
                f"rank={ab['bridge_hidden_rank']}, cond={ab['bridge_hidden_cond']}) ==="
            )
            for mode in VALID_STEERING_MODES:
                r = ab["modes"][mode]
                print(
                    f"  {mode:10s}: exact={r['exact_match_hits']}/{r['n_positive_probes']} "
                    f"lp_top1={r['top1_logprob_hits']}/{r['n_positive_probes']} "
                    f"mean_lp={r['mean_target_logprob']:7.3f} "
                    f"d_lp={r['mean_delta_logprob_vs_neither']:+7.3f} "
                    f"margin={r['mean_target_vs_rival_margin']:+7.3f} "
                    f"hold={r['hold_silent_hits']}/{r['hold_traps_total']} "
                    f"hops0_peak={r['hops0_native_peak_match_hits']}/{r['hops0_genuine_probes_total']} "
                    f"hops0_glare={r['hops0_glare_silent_hold']} "
                    f"pgrow={r['prompt_growth_across_turns']}"
                )
    print("\nARM5_CROSS_FAMILY:", json.dumps(arm5_cross_family, sort_keys=True))
    print(
        "LIVE_GAUNTLET_SUMMARY:",
        json.dumps(
            {k: v for k, v in gauntlet_summary.items() if k != "per_probe_gauntlet_trace"},
            sort_keys=True,
        ),
    )


if __name__ == "__main__":
    main()
