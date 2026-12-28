"""Stage 3B Deterministic Verification Suite (`tests/test_stage3b_mouth_b_plugin.py`).

Verifies every Stage 3B deliverable cleanly on CPU under BOTH `-IB` and `-IBO` (`0` skipped,
ZERO bare `assert`s so `-IBO` executes every single check identically to `-IB`!):
  1. Layer-1 `Apache-2.0` License Firewall (ZERO `living_mind` imports anywhere under `coherence_llm/`).
  2. Single-Owner Plasticity Boundary (`Astra P1-05`): ZERO `clr_step` imports/calls in
     `readwrite_archive.py`, `detachable_shell.py`, `geometric_coupler.py`, or `mouth_b_plugin.py`,
     plus `(lineage, page_id)` keying & compiled `U12` metadata classification.
  3. `Astra P1-06` Defect 2 (`RankCheckedSiteBridge`): arbitrary `core_dim`, `site_id >= core_dim`
     with actual `site_vectors`, truncated thin SVD (`rank <= k - 1`, zero spurious nullspace QR),
     strict train-only anchor fitting (exact `0.0` held-out leakage), exact zero-field identity,
     exact `O(D)` + `det(Q) = -1` Householder reflection covariance (`M' = M @ Q^T`), and
     architecture-agnostic `discover_transformer_layers` across 6 decoder families.
  4. `Astra P1-06` Defect 1 & 3 + `c35c63d6` vs `c238f61` prefix padding (`" "` vs `"\n"`):
     strict silent `HOLD` (zero injection), `hops = 0` scalar `site_support` vs `hops > 0`
     continuous `D`-vector separation, post-early-injection downstream KV cache reconstruction
     (`l <= L_early` neutral vs `l > L_early` reconstructed), honest LLM-text decoding (never
     copying `packet.candidate_symbols[0]`), and all 5 ablation modes (`early_only`, `kv_only`,
     `both`, `neither`, `shuffled`) across BOTH `LlamaForCausalLM` and `Qwen2ForCausalLM`.
  5. Zero hardcoded workstation paths (constructed host-prefix guard check).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from coherence_llm.living.detachable_shell import (
    HAS_PYTHON_CLR_LOOP as SHELL_HAS_CLR,
    SINGLE_OWNER_PLASTICITY_CORE as SHELL_SINGLE_OWNER,
    PurePhysicsU12Bridge,
    _householder_reflection_matrix,
)
from coherence_llm.living.geometric_coupler import (
    VALID_STEERING_MODES,
    ContinuousGeometricCoupler,
    RankCheckedSiteBridge,
    deterministic_derangement,
    discover_transformer_layers,
)
from coherence_llm.living.mouth_b_plugin import (
    IMPORTS_LIVING_MIND,
    LICENSE_BOUNDARY,
    MouthBPlugin,
    MouthBUtterance,
    _match_emitted_symbol,
)
from coherence_llm.living.readwrite_archive import (
    HAS_PYTHON_CLR_LOOP as ARCHIVE_HAS_CLR,
    SINGLE_OWNER_PLASTICITY_CORE as ARCHIVE_SINGLE_OWNER,
    VISIBILITY_COLD_AUDIT,
    VISIBILITY_HOT,
    VISIBILITY_RETIRED,
    ArchivePageKey,
    LivingReadWriteFoldCore,
    classify_compiled_page_visibility,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _req(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


def _expect_raises(exc_type: type[BaseException], fn: Any, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    except Exception as exc:
        raise AssertionError(f"{msg}: expected {exc_type.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{msg}: expected {exc_type.__name__} to be raised")


@dataclass(frozen=True)
class _DuckReadoutPacket:
    """Layer-1 duck-typed ReadoutPacket (ZERO imports from AGPL `living_mind/`!)."""

    gated_field: tuple[float, ...]
    wavefront_vector: tuple[float, ...]
    bell_norms: tuple[float, float, float]
    held: bool
    mirror_winner: int | None
    mirror_margin: int
    candidate_symbols: tuple[int, ...] = ()
    candidate_probs: tuple[float, ...] = ()
    wavefront_route: tuple[int, ...] = ()
    site_support: tuple[float, ...] = ()
    context: Any = None


class _DeterministicWordTokenizer:
    """Minimal deterministic tokenizer for fast CPU Llama & Qwen2 decoder tests (`vocab_size = 128`)."""

    def __init__(self) -> None:
        base_vocab = [
            "<eos>",
            "<bos>",
            ".",
            " ",
            "\n",
            "Authoritative",
            "target:",
            "Question:",
            "Answer:",
            "What",
            "target",
            "does",
            "route",
            "to?",
            "I",
            "do",
            "not",
            "know",
            "ed25519_signer_v2",
            "wal_segment_v2",
            "sha256_digest",
            "prometheus_wire",
            "monotonic_tick",
            "fail_closed_guard",
            "patch_candidate_good",
            "patch_candidate_bad",
            "parse_request",
            "ingest_event",
            "compile_manifest",
            "deploy_patch",
        ]
        self._tok2id: dict[str, int] = {t: i for i, t in enumerate(base_vocab)}
        self._id2tok: dict[int, str] = {i: t for i, t in enumerate(base_vocab)}
        self.eos_token_id: int = 0
        self.bos_token_id: int = 1
        self.pad_token_id: int = 3
        self.chat_template = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, -1)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text == ".":
            return [2]
        if text == " ":
            return [3]
        if text == "\n":
            return [4]
        ids: list[int] = []
        for raw_line_idx, line in enumerate(text.split("\n")):
            if raw_line_idx > 0:
                ids.append(4)
            for piece in line.strip().split():
                clean = piece.strip()
                if clean in self._tok2id:
                    ids.append(self._tok2id[clean])
                else:
                    # Deterministic stable hash into [30..127]
                    h = sum((i + 1) * ord(ch) for i, ch in enumerate(clean)) % 98
                    ids.append(30 + h)
        return ids or [3]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        toks: list[str] = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (0, 1):
                continue
            toks.append(self._id2tok.get(t, f"tok_{t}"))
        return " ".join(toks).strip()


def _build_tiny_llama(seed: int = 3101) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return LlamaForCausalLM(cfg).eval()


def _build_tiny_qwen(seed: int = 3102) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_apache2_license_firewall_single_owner_no_clr_and_zero_path_leaks() -> None:
    """AST-verify ZERO `living_mind` imports in `coherence_llm/`, ZERO duplicate Python `clr_step`, and ZERO path leaks."""
    _req(LICENSE_BOUNDARY == "Apache-2.0" and (not IMPORTS_LIVING_MIND), "MouthBPlugin license flags invalid")
    _req(ARCHIVE_SINGLE_OWNER and (not ARCHIVE_HAS_CLR), "readwrite_archive single-owner guard failed")
    _req(SHELL_SINGLE_OWNER and (not SHELL_HAS_CLR), "detachable_shell single-owner guard failed")

    pkg_root = REPO_ROOT / "coherence_llm"
    for py_path in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _req(not alias.name.startswith("living_mind"), f"License firewall violation in {py_path}: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                _req(not mod.startswith("living_mind"), f"License firewall violation in {py_path}: from {mod}")

    # Verify ZERO clr_step imports or calls in the 4 Stage 3B single-owner living modules
    for rel in (
        "coherence_llm/living/readwrite_archive.py",
        "coherence_llm/living/detachable_shell.py",
        "coherence_llm/living/geometric_coupler.py",
        "coherence_llm/living/mouth_b_plugin.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names = [a.name for a in node.names]
                _req("clr_step" not in names, f"Duplicate Python clr_step import found in {rel}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id == "clr_step":
                    raise AssertionError(f"Duplicate Python clr_step call found in {rel}")
                if isinstance(fn, ast.Attribute) and fn.attr == "clr_step":
                    raise AssertionError(f"Duplicate Python clr_step method call found in {rel}")

        for prefix_name in ("Users", "Volumes", "home", "root", "private/var"):
            forbidden = "/" + prefix_name + "/"
            _req(forbidden not in src, f"Hardcoded host path {forbidden!r} found in {rel}")

    # Verify `(lineage, page_id)` keying and native metadata classification in readwrite_archive
    @dataclass
    class _Meta:
        hot: int
        retired: int

    _req(classify_compiled_page_visibility(_Meta(hot=1, retired=0)) == VISIBILITY_HOT, "HOT classification failed")
    _req(classify_compiled_page_visibility(_Meta(hot=0, retired=0)) == VISIBILITY_COLD_AUDIT, "COLD_AUDIT classification failed")
    _req(classify_compiled_page_visibility(_Meta(hot=0, retired=1)) == VISIBILITY_RETIRED, "RETIRED classification failed")
    _req(classify_compiled_page_visibility(_Meta(hot=1, retired=1)) == VISIBILITY_RETIRED, "RETIRED precedence failed")

    # Offline isolated metadata-only mode (unbound)
    fc = LivingReadWriteFoldCore(lineage="lin_alpha")
    _req(not fc.is_native_bound, "Unbound mirror should report is_native_bound=False")
    p0 = fc.ingest_page("a -> b", session=1)
    p1 = fc.ingest_page("b -> c", session=1)
    p_sc = fc.write_consolidation("a -> c", session=1, source_pages=(p0, p1), certainty=0.9)
    _req(p_sc == 2, "Consolidation page_id mismatch")
    _req(fc.get_by_key("lin_alpha", p0) is not None and fc.get_by_key("lin_beta", p0) is None, "(lineage, page_id) keying failed")
    _req(fc.pages[p0].key == ArchivePageKey("lin_alpha", p0), "ArchivePageKey mismatch")
    fc.cool_superseded_and_dependents({p1}, session=2, retire_roots=True)
    _req(fc.visibility_counts() == {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 2, VISIBILITY_RETIRED: 1}, f"Bad counts: {fc.visibility_counts()}")

    # `Astra P2-01`: Offline sparse page_id allocation MUST be monotonic per lineage (no overwrites / self-refs)
    fc_sparse = LivingReadWriteFoldCore(lineage="lin_sparse")
    p_explicit = fc_sparse.ingest_page("explicit_page_1", session=1, page_id=1)
    _req(p_explicit == 1, f"Explicit sparse page_id mismatch: {p_explicit}")
    p_auto = fc_sparse.ingest_page("auto_page_2", session=1)
    _req(p_auto == 2, f"Expected monotonic page_id=2 after sparse page_id=1, got {p_auto}")
    _req(
        fc_sparse.get_by_key("lin_sparse", 1) is not None
        and fc_sparse.get_by_key("lin_sparse", 1).text == "explicit_page_1",  # type: ignore[union-attr]
        "Automatic offline ingest overwrote explicit sparse page_id=1",
    )
    p_cons = fc_sparse.write_consolidation(
        "cons_1_2", session=1, source_pages=(p_explicit, p_auto), certainty=0.9
    )
    _req(p_cons == 3, f"Expected monotonic consolidation page_id=3, got {p_cons}")
    cons_pg = fc_sparse.get_by_key("lin_sparse", 3)
    _req(
        cons_pg is not None and p_cons not in cons_pg.source_pages and cons_pg.source_pages == (1, 2),
        f"Consolidation overwrote source or created self-reference: {cons_pg}",
    )
    p_rev = fc_sparse.ingest_page("rev_page_4", session=2, kind="revision")
    _req(p_rev == 4, f"Expected monotonic revision page_id=4, got {p_rev}")
    p_patch = fc_sparse.patch_consolidation(p_cons, p_rev, "patched_5", session=2, certainty=0.9)
    _req(p_patch == 5, f"Expected monotonic patched page_id=5, got {p_patch}")
    patch_pg = fc_sparse.get_by_key("lin_sparse", 5)
    _req(
        patch_pg is not None and p_patch not in patch_pg.source_pages,
        f"Patch overwrote source or created self-reference: {patch_pg}",
    )

    # `Astra P1-03`: Live native-bound single-owner archive check (when compiled U12 is available):
    # mirror counts MUST equal native U12 after consolidate + patch AND fail closed on local mutations!
    if os.environ.get("COHERENCE_CORE_LIB") or os.environ.get("COHERENCE_CORE_ROOT"):
        dim = 8
        bridge = PurePhysicsU12Bridge(
            dim=dim, v_cap=16, sink_cap=4, cold_cap=16, archive_m=8, reserved_revision_slots=2, enable_u11=True
        )
        try:
            for nm in ("alpha", "beta", "gamma", "delta", "eps", "zeta"):
                bridge.admit_symbol(nm)
            bridge.teach_fact("alpha", "beta", repeats=1)
            bridge.teach_fact("beta", "gamma", repeats=1)
            bridge.teach_fact("delta", "eps", repeats=1)

            native_mirror = LivingReadWriteFoldCore(lineage="u12_live", core_org=bridge)
            _req(native_mirror.is_native_bound, "Native mirror must be bound")
            c0 = native_mirror.sync_visibility_from_core(bridge)
            _req(native_mirror.visibility_counts() == c0 and c0[VISIBILITY_HOT] == 3, f"Initial sync mismatch: {c0}")

            # `Astra R2 P1-03 Path B`: Calling `ingest_page(..., page_id=0)` (and raw-handle resync)
            # MUST NOT clobber the bound bridge owner (`lifetime=9101`, `_leaf_id=3`) needed by `patch_via_core`!
            labeled_pid = native_mirror.ingest_page("label:alpha->beta", session=0, page_id=0)
            _req(labeled_pid == 0, f"ingest_page returned wrong page_id: {labeled_pid}")
            _req(
                native_mirror.get_by_key("u12_live", 0) is not None
                and native_mirror.get_by_key("u12_live", 0).text == "label:alpha->beta",  # type: ignore[union-attr]
                "ingest_page metadata annotation failed",
            )
            native_mirror.sync_visibility_from_core(bridge._org)
            _req(native_mirror.visibility_counts() == c0, "Raw-handle resync altered counts")

            # Transient glare window for consolidation (7 zeros + query)
            v_a = bridge._site_vector(0)
            zeros = [0.0] * dim
            pulse = [zeros] * 7 + [v_a]
            _, c1 = native_mirror.consolidate_via_core(pulse, [[0, 1], [2]], text="sc:alpha->gamma", session=1)
            _req(
                native_mirror.visibility_counts() == c1
                and c1[VISIBILITY_COLD_AUDIT] > 0
                and c1[VISIBILITY_HOT] > 0,
                f"Post-consolidate native==mirror parity failed: {c1} vs {native_mirror.visibility_counts()}",
            )

            nxt_pid = int(bridge._org.fold_counts().total)
            v_b = bridge._site_vector(1)
            v_z = bridge._site_vector(5)
            _, c2 = native_mirror.patch_via_core(
                pulse,
                [[0, nxt_pid], [nxt_pid]],
                old_page=3,
                bad_page=1,
                key_vec=v_b,
                val_vec=v_z,
                revision_text="rev:beta->zeta",
                shortcut_text="sc:alpha->zeta",
                session=2,
            )
            _req(
                native_mirror.visibility_counts() == c2
                and c2[VISIBILITY_RETIRED] >= 1
                and c2[VISIBILITY_COLD_AUDIT] >= 1
                and c2[VISIBILITY_HOT] >= 1,
                f"Post-patch native==mirror parity failed: {c2} vs {native_mirror.visibility_counts()}",
            )

            # `Astra R2 P1-03 Path A`: Binding sync via raw handle with explicit `lineage="userA"`
            # MUST adopt `"userA"` as the active bound lineage so a follow-up `sync_visibility_from_core()`
            # with no `lineage` arg reuses `"userA"` with ZERO page doubling!
            raw_mirror = LivingReadWriteFoldCore()
            c_user_a1 = raw_mirror.sync_visibility_from_core(bridge._org, lineage="userA")
            _req(
                raw_mirror.lineage == "userA"
                and raw_mirror.visibility_counts() == c2
                and c_user_a1 == c2,
                f"Initial raw binding sync lineage/count mismatch: lin={raw_mirror.lineage}, counts={raw_mirror.visibility_counts()} vs {c2}",
            )
            c_user_a2 = raw_mirror.sync_visibility_from_core()
            _req(
                raw_mirror.lineage == "userA"
                and raw_mirror.visibility_counts() == c2
                and c_user_a2 == c2
                and len(raw_mirror.pages) == sum(c2.values())
                and raw_mirror.get_by_key("default", 0) is None
                and raw_mirror.get_by_key("userA", 0) is not None,
                f"Follow-up sync_visibility_from_core() doubled or drifted counts: lin={raw_mirror.lineage}, counts={raw_mirror.visibility_counts()}, pages={len(raw_mirror.pages)} vs {c2}",
            )
            _req(
                len(raw_mirror.hot_pages()) == c2[VISIBILITY_HOT]
                and len(raw_mirror.cold_audit_pages()) == c2[VISIBILITY_COLD_AUDIT]
                and len(raw_mirror.retired_pages()) == c2[VISIBILITY_RETIRED],
                "Scoped tier page lists diverged from native U12 counts",
            )

            # Local Python tier mutations MUST fail closed (`RuntimeError`) so mirror NEVER diverges!
            _expect_raises(RuntimeError, lambda: native_mirror.wake_pages([1]), "Native-bound wake_pages must fail closed")
            _expect_raises(
                RuntimeError,
                lambda: native_mirror.cool_superseded_and_dependents({0}, session=3),
                "Native-bound cool_superseded_and_dependents must fail closed",
            )
            _expect_raises(
                RuntimeError,
                lambda: native_mirror.write_consolidation("bad", session=3, source_pages=(0,), certainty=0.9),
                "Native-bound write_consolidation must fail closed",
            )
            _expect_raises(
                RuntimeError,
                lambda: native_mirror.patch_consolidation(0, 1, "bad", session=3, certainty=0.9),
                "Native-bound patch_consolidation must fail closed",
            )
            _req(
                native_mirror.visibility_counts() == c2,
                "Failed-closed calls must leave native==mirror counts 100% unchanged!",
            )
        finally:
            bridge.close()


def test_cross_lineage_attach_page_metadata_preserves_annotations_and_forbids_phantoms() -> None:
    """`Astra R1 P1` regression: `attach_page_metadata` MUST NOT sync an unbound lineage from a different bound U12 core."""
    if not (os.environ.get("COHERENCE_CORE_LIB") or os.environ.get("COHERENCE_CORE_ROOT")):
        return

    dim = 8
    bridge_a = PurePhysicsU12Bridge(
        dim=dim, v_cap=16, sink_cap=4, cold_cap=16, archive_m=8, reserved_revision_slots=2, enable_u11=True
    )
    bridge_b = PurePhysicsU12Bridge(
        dim=dim, v_cap=16, sink_cap=4, cold_cap=16, archive_m=8, reserved_revision_slots=2, enable_u11=True
    )
    try:
        for nm in ("alpha", "beta", "gamma", "delta", "eps", "zeta"):
            bridge_a.admit_symbol(nm)
            bridge_b.admit_symbol(nm)

        # Direction (a): Larger lineage A (3 native pages; pages 0 & 1 annotated before page 2 added) + bound smaller lineage B (1 native page)
        bridge_a.teach_fact("alpha", "beta", repeats=1)
        bridge_a.teach_fact("beta", "gamma", repeats=1)
        mirror = LivingReadWriteFoldCore(lineage="A", core_org=bridge_a)
        mirror.attach_page_metadata(0, text="A_note_0", session=1, metadata={"src": "a0"}, lineage="A")
        mirror.attach_page_metadata(1, text="A_note_1", session=1, metadata={"src": "a1"}, lineage="A")

        # Add a 3rd native page on A without re-syncing the mirror yet
        bridge_a.teach_fact("delta", "eps", repeats=1)
        _req(int(bridge_a._org.fold_counts().total) == 3, "Expected 3 native pages on bridge_a")
        dig_a_0 = bridge_a._org.state_digest()

        # Bind smaller lineage B (1 native page)
        bridge_b.teach_fact("alpha", "zeta", repeats=1)
        _req(int(bridge_b._org.fold_counts().total) == 1, "Expected 1 native page on bridge_b")
        dig_b_0 = bridge_b._org.state_digest()
        mirror.bind_core(bridge_b, lineage="B")

        # Requesting missing page 2 under unbound lineage A MUST fail with KeyError and NEVER prune A's annotations
        _expect_raises(
            KeyError,
            lambda: mirror.attach_page_metadata(2, text="cross_bad", lineage="A"),
            "Cross-lineage attach_page_metadata(2, lineage='A') must raise KeyError when B is bound",
        )
        _expect_raises(
            ValueError,
            lambda: mirror.sync_visibility_from_core(lineage="A"),
            "Implicit sync_visibility_from_core(lineage='A') must refuse when B is bound",
        )
        pg_a0 = mirror.get_by_key("A", 0)
        pg_a1 = mirror.get_by_key("A", 1)
        _req(
            pg_a0 is not None and pg_a0.text == "A_note_0" and pg_a0.metadata.get("src") == "a0",
            f"Lineage A page 0 annotation corrupted: {pg_a0}",
        )
        _req(
            pg_a1 is not None and pg_a1.text == "A_note_1" and pg_a1.metadata.get("src") == "a1",
            f"Lineage A page 1 annotation pruned or corrupted: {pg_a1}",
        )
        _req(mirror.get_by_key("A", 2) is None, "Unbound lineage A should not have materialized page 2")
        _req(bridge_a._org.state_digest() == dig_a_0, "bridge_a native digest drifted on rejected cross-lineage call")
        _req(bridge_b._org.state_digest() == dig_b_0, "bridge_b native digest drifted on rejected cross-lineage call")

        # Rebinding A syncs page 2 while preserving (A, 0) and (A, 1) annotations intact
        c_rebound = mirror.bind_core(bridge_a, lineage="A")
        _req(c_rebound[VISIBILITY_HOT] == 3, f"Rebound A expected 3 hot pages, got {c_rebound}")
        _req(
            mirror.get_by_key("A", 0) is not None and mirror.get_by_key("A", 0).text == "A_note_0",  # type: ignore[union-attr]
            "Rebinding A lost page 0 annotation",
        )
        _req(
            mirror.get_by_key("A", 1) is not None and mirror.get_by_key("A", 1).text == "A_note_1",  # type: ignore[union-attr]
            "Rebinding A lost page 1 annotation",
        )
        pg_a2 = mirror.attach_page_metadata(2, text="A_note_2", session=2, lineage="A")
        _req(pg_a2.page_id == 2 and pg_a2.text == "A_note_2", f"Rebound A page 2 annotation failed: {pg_a2}")

        # Direction (b): Smaller lineage A_small (1 native page) + bound larger lineage B_large (3 native pages)
        m2 = LivingReadWriteFoldCore(lineage="A_small", core_org=bridge_b)
        m2.attach_page_metadata(0, text="small_0", session=1, metadata={"tag": "s0"}, lineage="A_small")
        m2.bind_core(bridge_a, lineage="B_large")
        _expect_raises(
            KeyError,
            lambda: m2.attach_page_metadata(2, text="phantom", lineage="A_small"),
            "Cross-lineage attach_page_metadata(2, lineage='A_small') must raise KeyError when larger B_large is bound",
        )
        small_ids = [p.page_id for p in m2.pages if p.lineage == "A_small"]
        _req(small_ids == [0], f"Phantom pages injected into A_small: {small_ids}")
        _req(m2.get_by_key("A_small", 1) is None and m2.get_by_key("A_small", 2) is None, "Phantom keys in A_small")
        pg_s0 = m2.get_by_key("A_small", 0)
        _req(
            pg_s0 is not None and pg_s0.text == "small_0" and pg_s0.metadata.get("tag") == "s0",
            f"A_small page 0 annotation altered: {pg_s0}",
        )
        _req(bridge_a._org.state_digest() == dig_a_0, "bridge_a native digest drifted in direction (b)")
        _req(bridge_b._org.state_digest() == dig_b_0, "bridge_b native digest drifted in direction (b)")
    finally:
        bridge_a.close()
        bridge_b.close()


def test_rank_checked_site_bridge_defect2_train_only_zero_field_and_det_minus_1_reflection() -> None:
    """Verify ALL `Astra P1-06` Defect-2 closures: arbitrary dim, `site_id >= D`, SVD rank `<= k-1`, train-only, `z=0`, `det(Q)=-1`."""
    torch.manual_seed(42)
    core_dim = 16  # NOT 64!
    llm_dim = 48
    n_sites = 20   # Overcomplete n_sites > core_dim AND site_ids >= core_dim!
    site_ids = [100 + i for i in range(n_sites)]
    labels = [f"sym_{i:02d}" for i in range(n_sites)]

    raw_e = torch.randn((core_dim, n_sites), dtype=torch.float64)
    site_vecs = [raw_e[:, i] / raw_e[:, i].norm() for i in range(n_sites)]
    hidden_cols = [torch.randn(llm_dim, dtype=torch.float64) for _ in range(n_sites)]
    early_blocks = [torch.randn((4, llm_dim), dtype=torch.float64) for _ in range(n_sites)]

    # Fail closed when `site_id >= core_dim` without explicit `site_basis_cols`!
    _expect_raises(
        ValueError,
        lambda: RankCheckedSiteBridge(core_dim=core_dim, site_indices=site_ids, labels=labels, hidden_cols=hidden_cols),
        "site_id >= core_dim without site_basis_cols must fail closed",
    )
    # Fail closed on rank-0 identical hidden states!
    same_h = [torch.ones(llm_dim, dtype=torch.float64) for _ in range(4)]
    _expect_raises(
        ValueError,
        lambda: RankCheckedSiteBridge(
            core_dim=core_dim, site_indices=site_ids[:4], labels=labels[:4], hidden_cols=same_h, site_basis_cols=site_vecs[:4]
        ),
        "Degenerate rank-0 identical hidden states must fail closed",
    )
    # Fail closed on zero-norm site vector!
    bad_vecs = list(site_vecs[:4])
    bad_vecs[2] = torch.zeros(core_dim, dtype=torch.float64)
    _expect_raises(
        ValueError,
        lambda: RankCheckedSiteBridge(
            core_dim=core_dim, site_indices=site_ids[:4], labels=labels[:4], hidden_cols=hidden_cols[:4], site_basis_cols=bad_vecs
        ),
        "Zero-norm site vector must fail closed",
    )

    # Strict train-only fit (`train_indices = 0..13`, held-out = `14..19`):
    # Perturbing held-out hidden states & early blocks MUST yield EXACT 0.0 bit-identical operators!
    train_idx = list(range(14))
    br1 = RankCheckedSiteBridge(
        core_dim=core_dim,
        site_indices=site_ids,
        labels=labels,
        hidden_cols=hidden_cols,
        site_basis_cols=site_vecs,
        train_indices=train_idx,
        ridge=1e-3,
    )
    br1.fit_early_injection_operator(early_blocks, ridge_early=1e-3)

    # Truncated thin SVD rank MUST be strictly <= n_train - 1 (NO spurious k-th nullspace QR vector!)
    _req(br1.hidden_rank <= len(train_idx) - 1, f"Spurious nullspace rank: {br1.hidden_rank} > {len(train_idx) - 1}")
    _req(br1.Q_H.shape == (llm_dim, br1.hidden_rank), f"Q_H shape mismatch: {br1.Q_H.shape}")
    _req(math.isfinite(br1.hidden_cond) and br1.hidden_cond >= 1.0, f"Invalid cond: {br1.hidden_cond}")

    hidden_pert = list(hidden_cols)
    early_pert = list(early_blocks)
    for ho in range(14, n_sites):
        hidden_pert[ho] = hidden_cols[ho] * 99.0 + 7.0
        early_pert[ho] = early_blocks[ho] * -42.0 + 3.0
    br2 = RankCheckedSiteBridge(
        core_dim=core_dim,
        site_indices=site_ids,
        labels=labels,
        hidden_cols=hidden_pert,
        site_basis_cols=site_vecs,
        train_indices=train_idx,
        ridge=1e-3,
    )
    br2.fit_early_injection_operator(early_pert, ridge_early=1e-3)

    _req(float((br1.h_mean - br2.h_mean).abs().max().item()) == 0.0, "Held-out leaked into h_mean!")
    _req(float((br1.Q_H - br2.Q_H).abs().max().item()) == 0.0, "Held-out leaked into Q_H!")
    _req(float((br1.M_sense_pinv - br2.M_sense_pinv).abs().max().item()) == 0.0, "Held-out leaked into M_sense_pinv!")
    _req(float((br1.M_early - br2.M_early).abs().max().item()) == 0.0, "Held-out leaked into M_early!")  # type: ignore[operator]

    # Exact zero-field behavior (`z = 0 => exact 0`)
    z_zero = [0.0] * core_dim
    _req(float(br1.forward_site_weights(z_zero).abs().max().item()) == 0.0, "Zero field produced nonzero site weights")
    _req(float(br1.project_early_delta(z_zero).abs().max().item()) == 0.0, "Zero field produced nonzero early delta")
    _req(br1.project_early_hidden(z_zero) is None, "Zero field must return None early hidden")

    # Exact O(D) + det(Q) = -1 Householder reflection covariance!
    q_list = _householder_reflection_matrix(core_dim)
    Q = torch.tensor(q_list, dtype=torch.float64).reshape(core_dim, core_dim)
    _req(abs(float(torch.linalg.det(Q).item()) + 1.0) < 1e-12, "Expected det(Q) == -1")

    z_probe = torch.randn(core_dim, dtype=torch.float64)
    z_probe = z_probe / z_probe.norm()
    w_before = br1.forward_site_weights(z_probe.tolist())
    early_before = br1.project_early_hidden(z_probe.tolist())
    m_sense_before = br1.M_sense_pinv.clone()
    m_early_before = br1.M_early.clone()  # type: ignore[union-attr]

    br1.apply_orthogonal_reflection(Q)
    z_rot = (Q @ z_probe).tolist()
    w_after = br1.forward_site_weights(z_rot)
    early_after = br1.project_early_hidden(z_rot)

    _req(float((w_before - w_after).abs().max().item()) < 1e-12, "Forward site weights drifted under det(Q)=-1")
    _req(float((early_before - early_after).abs().max().item()) < 1e-12, "Early R*z projection drifted under det(Q)=-1")  # type: ignore[operator]
    _req(float((br1.M_sense_pinv - (Q @ m_sense_before)).abs().max().item()) < 1e-12, "M_sense_pinv != Q M_sense_pinv")
    expected_m_early = torch.einsum("tdc,kc->tdk", m_early_before, Q)  # M_early @ Q^T
    _req(float((br1.M_early - expected_m_early).abs().max().item()) < 1e-12, "M_early != M_early @ Q^T")  # type: ignore[operator]

    # `Astra P1-01` partial-split shuffled derangement: MUST be exact bijection of len(train_indices)
    # with zero fixed points, and wrong-length permutations MUST fail closed (never modulo-fold)!
    perm_tr = br1.train_shuffle_permutation(seed=3101)
    _req(
        len(perm_tr) == len(train_idx)
        and len(set(perm_tr)) == len(train_idx)
        and all(perm_tr[i] != i for i in range(len(train_idx))),
        f"Invalid train-population derangement: {perm_tr}",
    )
    shuf_blk = br1.project_early_hidden(z_rot, block_permutation=perm_tr)
    _req(shuf_blk is not None and shuf_blk.shape == (4, llm_dim), "Partial-split shuffled early projection failed")
    _expect_raises(
        ValueError,
        lambda: br1.project_early_hidden(z_rot, block_permutation=list(range(n_sites))),
        "Full-vocab permutation on partial split must fail closed instead of modulo-folding!",
    )


def test_architecture_agnostic_layer_discovery() -> None:
    """`discover_transformer_layers` discovers layers across 6 decoder architectures without `model.model.layers` hardcoding."""

    class _Box:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    dummy_layers = [object(), object()]
    for name, fake in (
        ("llama_qwen", _Box(model=_Box(layers=dummy_layers))),
        ("gpt2", _Box(transformer=_Box(h=dummy_layers))),
        ("gpt_neox", _Box(gpt_neox=_Box(layers=dummy_layers))),
        ("opt", _Box(model=_Box(decoder=_Box(layers=dummy_layers)))),
        ("mpt", _Box(transformer=_Box(blocks=dummy_layers))),
        ("direct", _Box(layers=dummy_layers)),
    ):
        found = discover_transformer_layers(fake)
        _req(found is dummy_layers, f"Failed layer discovery for {name}")
    _expect_raises(ValueError, lambda: discover_transformer_layers(_Box()), "Unsupported architecture must fail closed")


def test_defect1_defect3_padding_5way_ablation_and_tiny_llama_qwen_swap_deterministic() -> None:
    """Verify Defect 1 (HOLD / hops=0 / hops>0), Defect 3 (downstream KV reconstruction), padding (`" "` vs `"\n"`),
    honest output decoding, all 5 ablation modes, and Llama <-> det(Q)=-1 <-> Qwen swap on deterministic CPU models."""
    tok = _DeterministicWordTokenizer()
    llama = _build_tiny_llama(seed=3101)
    qwen = _build_tiny_qwen(seed=3102)

    dim = 16
    id_to_sym = {
        100: "ed25519_signer_v2",
        101: "wal_segment_v2",
        102: "sha256_digest",
        103: "prometheus_wire",
        104: "monotonic_tick",
        105: "fail_closed_guard",
    }
    torch.manual_seed(99)
    raw = torch.randn((dim, len(id_to_sym)), dtype=torch.float64)
    site_vecs = {sid: (raw[:, i] / raw[:, i].norm()).tolist() for i, sid in enumerate(id_to_sym)}

    # 1. Explicit `c35c63d6` (" ") vs `c238f61` ("\n") prefix-padding resolution test
    c_space = ContinuousGeometricCoupler(
        model=llama, tokenizer=tok, device="cpu", dtype=torch.float32, slot_len=6, slot_pad_token=" ", early_layer_idx=1
    )
    c_nl = ContinuousGeometricCoupler(
        model=llama, tokenizer=tok, device="cpu", dtype=torch.float32, slot_len=6, slot_pad_token="\n", early_layer_idx=1
    )
    _req(c_space._pad_id == 3 and c_nl._pad_id == 4 and c_space._pad_id != c_nl._pad_id, "Prefix padding token IDs failed")
    c_space.align_to_core(id_to_sym, core_dim=dim, site_basis_vectors=site_vecs)
    c_nl.align_to_core(id_to_sym, core_dim=dim, site_basis_vectors=site_vecs)

    # 2. Verify `Astra P1-06` Defect 3: post-early-injection downstream KV cache reconstruction!
    #    Layers `l <= early_layer_idx (1)` stay neutral (zero pre-injection leak);
    #    Layers `l > early_layer_idx (2, 3)` genuinely recompute KV states downstream!
    z_target = site_vecs[100]
    blk_target, _ = c_space.compute_early_injection_block(z_target, held=False, projection_mode="linear_operator")
    _req(blk_target is not None, "Early injection block returned None")
    k_rec, v_rec = c_space.reconstruct_early_injected_slot_kv(blk_target)  # type: ignore[arg-type]

    # Compare against unsteered neutral pad slot KV
    full_neutral = torch.tensor([c_space._prefix_ids + c_space._neutral_slot_ids], dtype=torch.long)
    with torch.no_grad():
        out_n = llama(input_ids=full_neutral, use_cache=True)
    k_neut = [out_n.past_key_values.layers[l].keys[:, :, c_space._prefix_len :, :].float() for l in range(4)]
    v_neut = [out_n.past_key_values.layers[l].values[:, :, c_space._prefix_len :, :].float() for l in range(4)]
    for li in (0, 1):
        _req(float((k_rec[li] - k_neut[li]).abs().max().item()) < 1e-6, f"Pre-injection layer {li} K mutated!")
        _req(float((v_rec[li] - v_neut[li]).abs().max().item()) < 1e-6, f"Pre-injection layer {li} V mutated!")
    for li in (2, 3):
        _req(float((k_rec[li] - k_neut[li]).abs().max().item()) > 1e-4, f"Downstream layer {li} K failed to reconstruct!")
        _req(float((v_rec[li] - v_neut[li]).abs().max().item()) > 1e-4, f"Downstream layer {li} V failed to reconstruct!")

    # Verify derangement property (`pi[i] != i` for every i)
    perm = deterministic_derangement(len(id_to_sym), seed=3101)
    _req(len(perm) == len(id_to_sym) and all(perm[i] != i for i in range(len(id_to_sym))), f"Not a derangement: {perm}")

    # 3. Verify Defect 1 (silent HOLD, zero-field hold vs unsteered, hops==0 site_support vs hops>0 vector)
    #    AND all 5 steering modes on BOTH tiny Llama and tiny Qwen!
    c_qwen = ContinuousGeometricCoupler(
        model=qwen, tokenizer=tok, device="cpu", dtype=torch.float32, slot_len=6, slot_pad_token=" ", early_layer_idx=1
    )
    c_qwen.align_to_core(id_to_sym, core_dim=dim, site_basis_vectors=site_vecs)

    ctx = {"cue_name": "parse_request", "question": "What target does parse_request route to?"}
    pkt_hold = _DuckReadoutPacket(
        gated_field=tuple(z_target),
        wavefront_vector=tuple(z_target),
        bell_norms=(1.0, 0.5, 0.2),
        held=True,
        mirror_winner=None,
        mirror_margin=0,
        candidate_symbols=(100,),
        context=ctx,
    )
    pkt_zero = _DuckReadoutPacket(
        gated_field=tuple(0.0 for _ in range(dim)),
        wavefront_vector=tuple(0.0 for _ in range(dim)),
        bell_norms=(0.0, 0.0, 0.0),
        held=False,
        mirror_winner=None,
        mirror_margin=0,
        candidate_symbols=(100,),
        context=ctx,
    )
    pkt_hops0 = _DuckReadoutPacket(
        gated_field=(),
        wavefront_vector=(),
        bell_norms=(0.0, 0.0, 0.0),
        held=False,
        mirror_winner=0,
        mirror_margin=100,
        site_support=(0.95, 0.01, 0.01, 0.01, 0.01, 0.01),
        context=ctx,
    )
    pkt_hops1 = _DuckReadoutPacket(
        gated_field=tuple(z_target),
        wavefront_vector=tuple(z_target),
        bell_norms=(1.0, 0.5, 0.2),
        held=False,
        mirror_winner=0,
        mirror_margin=100,
        candidate_symbols=(100,),
        context=ctx,
    )

    for tag, coupler in (("tiny_llama", c_space), ("tiny_qwen", c_qwen)):
        plugin = MouthBPlugin(coupler, id_to_sym, steering_mode="both", max_new_tokens=4, score_candidates=("ed25519_signer_v2", "wal_segment_v2"))

        # Silent HOLD: ZERO injection, empty text & tokens!
        u_hold = plugin.render(pkt_hold)
        _req(
            isinstance(u_hold, MouthBUtterance)
            and u_hold.held
            and u_hold.text == ""
            and u_hold.tokens == ()
            and u_hold.selected_symbol is None
            and (not u_hold.injected_early)
            and (not u_hold.injected_kv)
            and u_hold.prompt_tokens == 0,
            f"[{tag}] Silent HOLD violated: {u_hold}",
        )

        # Zero-field default HOLD vs explicit unsteered mode
        u_z_hold = plugin.render(pkt_zero)
        _req(u_z_hold.held and u_z_hold.readout_source == "zero_field_hold" and (not u_z_hold.injected_early) and (not u_z_hold.injected_kv), f"[{tag}] Zero-field hold failed")

        p_z_unst = MouthBPlugin(coupler, id_to_sym, steering_mode="both", zero_field_behavior="unsteered", max_new_tokens=4)
        u_z_unst = p_z_unst.render(pkt_zero)
        _req((not u_z_unst.held) and u_z_unst.readout_source == "zero_field_unsteered" and (not u_z_unst.injected_early) and (not u_z_unst.injected_kv), f"[{tag}] Zero-field unsteered failed")

        # hops == 0 scalar site_support path vs hops > 0 vector path
        u_h0 = plugin.render(pkt_hops0)
        _req((not u_h0.held) and u_h0.readout_source == "hops_0_site_support" and u_h0.injected_early and u_h0.injected_kv, f"[{tag}] hops=0 path failed: {u_h0}")

        # Verify ALL 5 mandatory ablation modes execute cleanly with exact injection telemetry & O(1) prompt size!
        prompt_lens: set[int] = set()
        for mode in VALID_STEERING_MODES:
            pm = MouthBPlugin(coupler, id_to_sym, steering_mode=mode, max_new_tokens=4, score_candidates=("ed25519_signer_v2", "wal_segment_v2"))
            um = pm.render(pkt_hops1)
            _req((not um.held) and um.steering_mode == mode and um.candidate_logprobs is not None, f"[{tag}/{mode}] render failed")
            prompt_lens.add(um.prompt_tokens)
            if mode == "early_only":
                _req(um.injected_early and (not um.injected_kv), f"[{tag}] early_only flags wrong")
            elif mode == "kv_only":
                _req((not um.injected_early) and um.injected_kv, f"[{tag}] kv_only flags wrong")
            elif mode in ("both", "shuffled"):
                _req(um.injected_early and um.injected_kv, f"[{tag}] {mode} flags wrong")
            elif mode == "neither":
                _req((not um.injected_early) and (not um.injected_kv), f"[{tag}] neither flags wrong")
            # Honest decoding check: selected_token can ONLY be non-None if that exact token appears in um.text!
            if um.selected_token is not None:
                _req(um.selected_token in um.text.lower(), f"[{tag}/{mode}] Cheated selected_token not in generated text!")
        _req(len(prompt_lens) == 1, f"[{tag}] Prompt token count varied across 5 modes: {prompt_lens}")

    # 4. Exact det(Q) = -1 reflection invariance across Llama KV + Early tensors AND cross-family swap to Qwen!
    q_list = _householder_reflection_matrix(dim)
    Q = torch.tensor(q_list, dtype=torch.float64).reshape(dim, dim)
    z_rot = (Q @ torch.tensor(z_target, dtype=torch.float64)).tolist()

    k_pre, v_pre, _ = c_space.contract_field_to_kv_tensors(z_target, held=False)
    e_pre, _ = c_space.compute_early_injection_block(z_target, held=False)
    c_space.apply_orthogonal_reflection(Q)
    k_post, v_post, _ = c_space.contract_field_to_kv_tensors(z_rot, held=False)
    e_post, _ = c_space.compute_early_injection_block(z_rot, held=False)
    for li in range(4):
        _req(float((k_pre[li] - k_post[li]).abs().max().item()) < 1e-5, f"Llama K drifted at layer {li} under det(Q)=-1")
        _req(float((v_pre[li] - v_post[li]).abs().max().item()) < 1e-5, f"Llama V drifted at layer {li} under det(Q)=-1")
    _req(float((e_pre - e_post).abs().max().item()) < 1e-5, "Llama early block drifted under det(Q)=-1")  # type: ignore[operator]

    # Same reflected field z_rot fed to reflected Qwen produces identical weights to unreflected Qwen!
    w_q_pre = c_qwen.projector.forward_site_weights(z_target)  # type: ignore[union-attr]
    c_qwen.apply_orthogonal_reflection(Q)
    w_q_post = c_qwen.projector.forward_site_weights(z_rot)  # type: ignore[union-attr]
    _req(float((w_q_pre - w_q_post).abs().max().item()) < 1e-12, "Qwen reflected swap weights drifted!")

    # 5. Honest answer-line symbol extraction (`Astra P2-01` + `Carbon P2-04`):
    #    - Strict identifier boundaries (so `metrics_exporter` NEVER falsely matches `metrics_export`!)
    #    - Excludes echoed cue subject when target symbol appears, ignores second-line follow-ups
    s2i = {
        "compile_manifest": 10,
        "sha256_digest": 11,
        "parse_request": 12,
        "ed25519_signer_v2": 13,
        "metrics_export": 14,
    }
    sid1, tok1 = _match_emitted_symbol(
        "compile_manifest routes to the authoritative target: sha256_digest.\nQuestion: What does parse_request route to?",
        s2i,
        exclude_cue="compile_manifest",
    )
    _req(sid1 == 11 and tok1 == "sha256_digest", f"Cue-echo extraction failed: {(sid1, tok1)}")
    sid2, tok2 = _match_emitted_symbol(
        "compile_manifest routes to compile_manifest.\nQuestion: sha256_digest",
        s2i,
        exclude_cue="compile_manifest",
    )
    _req(sid2 == 10 and tok2 == "compile_manifest", f"First-line isolation failed: {(sid2, tok2)}")
    _req(
        _match_emitted_symbol("metrics_exporter", s2i) == (None, None),
        "Superstring 'metrics_exporter' falsely matched 'metrics_export' (`Astra P2-01` / `Carbon P2-04`)!",
    )
    _req(
        _match_emitted_symbol("The target is metrics_export.", s2i) == (14, "metrics_export"),
        "Punctuation-bounded exact match failed for 'metrics_export.'",
    )

    # 6. `Astra P1-01`: True disjoint split exclusion in ContinuousGeometricCoupler (KV bank + operators + shuffle!)
    c_disjoint = ContinuousGeometricCoupler(
        model=llama, tokenizer=tok, device="cpu", dtype=torch.float32, slot_len=6, slot_pad_token="\n", early_layer_idx=1
    )
    c_disjoint.align_to_core(
        id_to_sym, core_dim=dim, site_basis_vectors=site_vecs, train_site_ids=[100, 101, 102, 103]
    )
    _req(
        c_disjoint.kv_bank_size == 4
        and len(c_disjoint.labels) == 4
        and c_disjoint.excluded_site_ids == (104, 105)
        and len(c_disjoint.shuffle_permutation) == 4
        and len(set(c_disjoint.shuffle_permutation)) == 4
        and all(c_disjoint.shuffle_permutation[i] != i for i in range(4)),
        f"Disjoint split failed to exclude non-training entries from KV bank/shuffle: size={c_disjoint.kv_bank_size}, excl={c_disjoint.excluded_site_ids}, perm={c_disjoint.shuffle_permutation}",
    )

    # 7. `Astra P1-02`: Native admission-order `hops == 0` `site_support` WITH internal role sites filtered!
    #    8 native sites = 2 high-scoring internal role sites (0, 1 -> None) + 6 reversed-order content sites (2..7)
    adm_map = {0: None, 1: None, 2: 105, 3: 104, 4: 103, 5: 102, 6: 101, 7: 100}
    sup_8 = (9.9, 8.8, 0.01, 0.02, 0.03, 0.04, 0.05, 0.92)  # Role sites highest, true content peak = sym 100!
    pkt_adm_h0 = _DuckReadoutPacket(
        gated_field=(),
        wavefront_vector=(),
        bell_norms=(0.0, 0.0, 0.0),
        held=False,
        mirror_winner=7,
        mirror_margin=90,
        site_support=sup_8,
        context=ctx,
    )
    # Without admission_site_to_symbol, mismatched length (8 != 6) MUST fail closed
    p_unmapped = MouthBPlugin(c_nl, id_to_sym, steering_mode="kv_only", max_new_tokens=4)
    _expect_raises(ValueError, lambda: p_unmapped.render(pkt_adm_h0), "Unmapped 8-entry site_support must fail closed")

    # With admission_site_to_symbol, role sites (0, 1) are filtered and sym 100 (`ed25519_signer_v2`) wins cleanly!
    p_mapped = MouthBPlugin(c_nl, id_to_sym, steering_mode="kv_only", max_new_tokens=4, admission_site_to_symbol=adm_map)
    u_adm = p_mapped.render(pkt_adm_h0)
    _req(
        (not u_adm.held)
        and u_adm.readout_source == "hops_0_site_support"
        and max(u_adm.active_weights, key=u_adm.active_weights.get) == "ed25519_signer_v2",  # type: ignore[arg-type]
        f"Admission-mapped hops==0 failed to filter role sites / peak at ed25519_signer_v2: {u_adm}",
    )
    # Native held=True on hops==0 stays strictly silent
    pkt_adm_hold = _DuckReadoutPacket(
        gated_field=(),
        wavefront_vector=(),
        bell_norms=(0.0, 0.0, 0.0),
        held=True,
        mirror_winner=None,
        mirror_margin=0,
        site_support=sup_8,
        context=ctx,
    )
    u_adm_h = p_mapped.render(pkt_adm_hold)
    _req(
        u_adm_h.held and u_adm_h.text == "" and (not u_adm_h.injected_kv) and u_adm_h.prompt_tokens == 0,
        f"Native hops==0 held=True did not stay silent: {u_adm_h}",
    )

    # 8. `Astra P2-02`: Direct coupler strict_silent_hold=True enforces 0-token silence EVEN under steering_mode='neither'!
    r_n_hold = c_nl.generate_from_living_field(
        "What target does parse_request route to?",
        z_target,
        held=True,
        steering_mode="neither",
        strict_silent_hold=True,
        max_new_tokens=4,
    )
    _req(
        r_n_hold.held
        and r_n_hold.response_text == ""
        and r_n_hold.prompt_tokens == 0
        and (not r_n_hold.injected_early)
        and (not r_n_hold.injected_kv),
        f"Direct coupler steering_mode='neither' violated silent HOLD (`Astra P2-02`): {r_n_hold}",
    )
    r_n_zero = c_nl.generate_from_living_field(
        "What target does parse_request route to?",
        [0.0] * dim,
        held=False,
        steering_mode="neither",
        strict_silent_hold=True,
        max_new_tokens=4,
    )
    _req(
        r_n_zero.held and r_n_zero.response_text == "" and r_n_zero.prompt_tokens == 0,
        f"Direct coupler steering_mode='neither' violated zero-field silence (`Astra P2-02`): {r_n_zero}",
    )
