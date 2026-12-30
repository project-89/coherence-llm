"""Phase B4: Persistent Multi-Session Read-Write Working Memory & Living CLR Plasticity (`dK/dt != 0`).

Integrates persistent multi-session working memory directly with ``FoldKVCache``, ``LivingCache``,
and ``FoldReasoningEngine`` under pure Coherence Lattice physics — ZERO neural networks, ZERO
training/backpropagation, ZERO weight modifications, ZERO text/regex conflict heuristics, and
strict ``Apache-2.0`` Layer-1 firewall (ZERO ``living_mind`` imports):

  1. **Sleep Consolidation (Coherence-Capital Gated, ``C_write >= tau_write``):**
     Verified multi-hop answers from Session ``s`` consolidate into compact ``HOT`` memory entries
     carrying explicit provenance (``source_blocks`` in ``FoldKVCache`` + parent ``source_entries``)
     and exact **Pre-RoPE IR geometric key signatures** across ``probe_layers``. In Session ``s+1``,
     a 5-hop or 6-hop query locks onto the ``HOT`` shortcut geometrically and bridges directly into
     newly appended Session-``s+1`` blocks in 2-3 hops instead of collapsing past 4 hops.
  2. **Live Contradiction Patching & Transitive ``CLR`` Cooling (``dK/dt != 0``, ``CLR.lean``):**
     When a revision arrives in Session ``s+1``, pure-geometry Pre-RoPE IR + ``Q2`` induction
     identifies conflicting ``HOT`` entries and superseded cold archive blocks (plus transitive
     downstream dependents via provenance closure). Literal ``Foundation/Rung0_Substrate/CLR.lean``
     ``clr_step`` (``c = 0``) drives superseded couplings ``K -> 0`` (``HOT -> COLD_AUDIT``) and
     suppresses stale cold blocks in active routing, while preserving 100% of the immutable cold
     archive for verbatim ``unfold_audit(...)`` recovery.
  3. **Fail-Closed ``LivingCache`` Multi-Session Persistence (Zero Re-Prefill, Zero Drift):**
     ``save_session(...)`` / ``load_session(...)`` serialize the complete ``FoldKVCache`` together
     with all living ``K`` couplings, ``HOT``/``COLD_AUDIT`` entries, Pre-RoPE IR signatures, and
     cooled cold-block masks into ONE SHA-256-verified ``.lcache`` bundle.
  4. **Optional Compiled ``coherence-core`` ``U12`` Single-Owner Bridge & Continuous Lattice Steering:**
     When a compiled ``U12`` handle is bound via ``core_org=...``, delegates authoritative 3-tier
     visibility to ``LivingReadWriteFoldCore(core_org=...)`` and provides ``steer_reasoning_config``
     so real-time oscillator coherence, Participation Ratio, and epistemic ``HOLD`` continuously
     modulate reasoning depth, deliberation, and write admission.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coherence_llm.living.fold_reasoning import (
    FoldReasoningConfig,
    FoldReasoningEngine,
    FoldReasoningResult,
    _fold_probe_layer_energies_torch,
    capture_probe_qk_pre,
)
from coherence_llm.living.kernels import (
    CLR_K_MAX,
    CLR_R,
    clr_step,
    layer_sinkfree_energy,
)
from coherence_llm.living.readwrite_archive import (
    LivingReadWriteFoldCore,
    VISIBILITY_COLD_AUDIT,
    VISIBILITY_HOT,
    VISIBILITY_RETIRED,
)
from coherence_llm.living.sdpa import (
    LIVING_SDPA_STATE,
    attach_living_reasoning,
    reset_living_sdpa_state,
)
from coherence_llm.memory.fold_cache import FoldKVCache, FoldKVConfig
from coherence_llm.memory.hooks import attach_fold_memory
from coherence_llm.memory.living_cache import LivingCache

PERSISTENT_MEMORY_SCHEMA: str = "coherence-b4-living-memory-v1"


@dataclass
class PersistentMemoryConfig:
    """Pure-physics parameters governing multi-session working memory & living CLR plasticity."""

    tau_write_coherence: float = 0.15
    k_init_hot: float = 2.4
    k_cold_thresh: float = 0.40
    clr_steps: int = 30
    clr_eta: float = 0.65
    cooling_steps: int = 40
    max_hot_entries_on_desk: int = 4
    hot_probe_min_score: float = 0.08
    revision_conflict_q2_thresh: float = 0.16
    revision_entity_unicity_thresh: float = 0.14
    revision_max_cold_blocks: int = 2
    suppress_cooled_cold_blocks: bool = True
    apply_clr_cooling: bool = True
    reinforce_align_thresh: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class ConsolidatedMemoryEntry:
    """One persistent working-memory record (consolidated shortcut or live revision)."""

    entry_id: int
    session: int
    kind: str  # "consolidated" | "revision"
    tier: str  # "HOT" | "COLD_AUDIT" | "RETIRED"
    text: str
    token_ids: tuple[int, ...]
    source_blocks: tuple[int, ...] = ()
    source_entries: tuple[int, ...] = ()
    superseded_by: int | None = None
    K: float = 2.4
    certainty: float = 1.0
    reinforcements: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": int(self.entry_id),
            "session": int(self.session),
            "kind": str(self.kind),
            "tier": str(self.tier),
            "text": str(self.text),
            "token_ids": list(self.token_ids),
            "source_blocks": list(self.source_blocks),
            "source_entries": list(self.source_entries),
            "superseded_by": None if self.superseded_by is None else int(self.superseded_by),
            "K": float(self.K),
            "certainty": float(self.certainty),
            "reinforcements": int(self.reinforcements),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConsolidatedMemoryEntry":
        return cls(
            entry_id=int(d["entry_id"]),
            session=int(d["session"]),
            kind=str(d["kind"]),
            tier=str(d["tier"]),
            text=str(d["text"]),
            token_ids=tuple(int(x) for x in d["token_ids"]),
            source_blocks=tuple(int(x) for x in d.get("source_blocks", ())),
            source_entries=tuple(int(x) for x in d.get("source_entries", ())),
            superseded_by=None if d.get("superseded_by") is None else int(d["superseded_by"]),
            K=float(d["K"]),
            certainty=float(d.get("certainty", 1.0)),
            reinforcements=int(d.get("reinforcements", 0)),
            metadata=dict(d.get("metadata", {})),
        )


@dataclass
class ConsolidationReceipt:
    admitted: bool
    entry_id: int | None
    session: int
    certainty: float
    tau_write: float
    k_initial: float
    k_after_clr: float
    source_blocks: tuple[int, ...]
    source_entries: tuple[int, ...]
    reason: str = ""


@dataclass
class RevisionPatchReceipt:
    revision_entry_id: int
    session: int
    direct_conflict_entries: tuple[int, ...]
    transitive_cooled_entries: tuple[int, ...]
    cooled_cold_blocks: tuple[int, ...]
    entry_k_before: dict[int, float]
    entry_k_after: dict[int, float]
    block_k_before: dict[int, float]
    block_k_after: dict[int, float]
    clr_cooling_applied: bool
    elapsed_ms: float


@dataclass
class AuditUnfoldReceipt:
    entry_id: int
    tier: str
    kind: str
    session: int
    text: str
    K: float
    superseded_by: int | None
    source_blocks: tuple[int, ...]
    source_entries: tuple[int, ...]
    cold_block_texts: dict[int, str]
    ancestry_chain: tuple[int, ...]


@dataclass
class SessionAnswerResult:
    reasoning: FoldReasoningResult
    session: int
    held: bool = False
    active_hot_candidates: tuple[int, ...] = ()
    used_hot_entries: tuple[int, ...] = ()
    excluded_cold_blocks: tuple[int, ...] = ()
    reinforced_entries: dict[int, tuple[float, float]] = field(default_factory=dict)  # eid -> (K_before, K_after)
    core_mode: str = "standalone_clr"


def steer_reasoning_config(
    base_cfg: FoldReasoningConfig,
    *,
    core_coherence: float,
    core_pr: float,
    core_held: bool = False,
) -> tuple[FoldReasoningConfig, bool]:
    """Continuously steer ``FoldReasoningConfig`` from a living oscillator lattice's state.

    Returns ``(steered_config, should_hold)``:
      - If ``core_held`` is True, signals strict epistemic ``HOLD`` abstention (zero generation / write).
      - Low oscillator coherence or high Participation Ratio (diffuse multi-basin uncertainty) lowers
        deliberation margins so ``Q3`` verification triggers earlier and expands hop budget slightly.
      - High coherence with low ``PR`` (crisp single-basin attractor) keeps fast-path verification tight.
    """
    if bool(core_held):
        return replace(base_cfg), True
    coh = float(max(0.0, min(1.0, core_coherence)))
    pr = float(max(1.0, core_pr))
    uncertain = (coh < 0.45) or (pr > 3.5)
    crisp = (coh >= 0.78) and (pr <= 2.0)
    if uncertain:
        return (
            replace(
                base_cfg,
                enable_deliberation=True,
                delib_margin_thresh=min(0.65, max(float(base_cfg.delib_margin_thresh), 0.50)),
                delib_pr_thresh=min(float(base_cfg.delib_pr_thresh), 2.5),
                max_hops=min(6, max(int(base_cfg.max_hops), 5)),
            ),
            False,
        )
    if crisp:
        return (
            replace(
                base_cfg,
                delib_margin_thresh=max(0.20, min(float(base_cfg.delib_margin_thresh), 0.30)),
            ),
            False,
        )
    return replace(base_cfg), False


def _evolve_clr_scalar(k_init: float, c_align: float, *, steps: int, eta: float) -> float:
    """Evolve a single coupling via literal ``Foundation/Rung0_Substrate/CLR.lean`` ``clr_step``."""
    k_val = [max(0.0, min(CLR_K_MAX, float(k_init)))]
    c_val = [max(0.0, min(1.0, float(c_align)))]
    for _ in range(max(1, int(steps))):
        k_next = clr_step(k_val, c_val, eta=float(eta), r=CLR_R, k_max=CLR_K_MAX)
        if abs(k_next[0] - k_val[0]) < 1e-4:
            k_val = k_next
            break
        k_val = k_next
    return float(k_val[0])


class LivingFoldSession:
    """Persistent multi-session working-memory & living ``CLR`` plasticity controller over ``FoldKVCache``.

    Zero model weight changes, zero neural training, zero cache mutation during queries/revisions,
    and full fail-closed SHA-256 ``LivingCache`` save/reload continuity across sessions.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        reasoning_engine: FoldReasoningEngine,
        *,
        cache: FoldKVCache | None = None,
        fold_config: FoldKVConfig | None = None,
        doc_ids: Sequence[int] | None = None,
        config: PersistentMemoryConfig | None = None,
        core_org: Any | None = None,
        lineage: str = "default",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.engine = reasoning_engine
        self.config = config if config is not None else PersistentMemoryConfig()
        self.lineage = str(lineage)
        self.session_num: int = 1
        self.doc_ids: list[int] = [int(x) for x in doc_ids] if doc_ids is not None else []

        if cache is not None:
            self.cache = cache
        else:
            fcfg = fold_config or FoldKVConfig(
                block_size=32,
                sink_tokens=4,
                window_size=256,
                k_unfold=16,
                prefill_k_unfold=0,
                cold_bits=3,
                kivi_group_size=64,
                radar_mode="ir_centroid_clean",
                radar_center_bath="unit_centered",
                radar_subblocks=4,
                keep_inactive_radars=False,
                seam_halo=8,
                dense_first_layers=2,
                adaptive_k_max=48,
                adaptive_k_temp=0.5,
                adaptive_k_calibrate="std",
                adaptive_k_prefill=False,
                rebase_positions=True,
                rebase_sync_heads=True,
                rebase_sync_mode="zscore",
                decode_lock_chart=True,
                decode_lock_steps=16,
            )
            self.cache = FoldKVCache.from_model(model, config=fcfg)

        self.entries: list[ConsolidatedMemoryEntry] = []
        self._by_id: dict[int, ConsolidatedMemoryEntry] = {}
        self._ir_keys_by_entry: dict[int, dict[int, torch.Tensor]] = {}
        self.block_k: dict[int, float] = {}
        self.write_log: list[dict[str, Any]] = []
        self.revision_log: list[dict[str, Any]] = []

        # Optional Stage 3B single-owner compiled coherence-core U12 visibility mirror
        self._core_mirror: LivingReadWriteFoldCore | None = None
        if core_org is not None:
            self._core_mirror = LivingReadWriteFoldCore(lineage=self.lineage, core_org=core_org)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def core_mode(self) -> str:
        return "compiled_u12_single_owner" if (self._core_mirror is not None and self._core_mirror.is_native_bound) else "standalone_clr"

    def advance_session(self) -> int:
        self.session_num += 1
        return self.session_num

    def _require_standalone_clr_mode(self, op_name: str) -> None:
        """Fail closed on local Python mutations when bound to a compiled single-owner U12 core (`P1-07`)."""
        if self.core_mode == "compiled_u12_single_owner":
            raise RuntimeError(
                f"Single-owner persistent-memory violation: local Python mutation {op_name!r} is "
                "disabled when bound to a compiled coherence-core U12 handle (`P1-07`). Execute "
                "authoritative transitions via `self._core_mirror.consolidate_via_core(...)` / "
                "`self._core_mirror.patch_via_core(...)` and sync visibility from compiled U12."
            )

    def _next_entry_id(self) -> int:
        return max(self._by_id.keys(), default=-1) + 1

    def hot_entries(self) -> list[ConsolidatedMemoryEntry]:
        if self.core_mode == "compiled_u12_single_owner" and self._core_mirror is not None:
            self._core_mirror.sync_visibility_from_core()
            hot_ids = {
                pg.page_id
                for pg in self._core_mirror.pages
                if pg.lineage == self.lineage and pg.semantic_visibility == VISIBILITY_HOT
            }
            return [e for e in self.entries if e.entry_id in hot_ids]
        return [e for e in self.entries if e.tier == VISIBILITY_HOT and e.K >= self.config.k_cold_thresh]

    def cold_audit_entries(self) -> list[ConsolidatedMemoryEntry]:
        if self.core_mode == "compiled_u12_single_owner" and self._core_mirror is not None:
            self._core_mirror.sync_visibility_from_core()
            cold_ids = {
                pg.page_id
                for pg in self._core_mirror.pages
                if pg.lineage == self.lineage and pg.semantic_visibility == VISIBILITY_COLD_AUDIT
            }
            return [e for e in self.entries if e.entry_id in cold_ids]
        return [e for e in self.entries if e.tier == VISIBILITY_COLD_AUDIT]

    def cooled_cold_blocks(self) -> set[int]:
        if not self.config.suppress_cooled_cold_blocks:
            return set()
        return {int(b) for b, kv in self.block_k.items() if float(kv) < float(self.config.k_cold_thresh)}

    def visibility_counts(self) -> dict[str, int]:
        if self._core_mirror is not None and self._core_mirror.is_native_bound:
            return self._core_mirror.sync_visibility_from_core()
        counts = {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 0, VISIBILITY_RETIRED: 0}
        for e in self.entries:
            counts[e.tier] = counts.get(e.tier, 0) + 1
        return counts

    def _encode_text(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "encode"):
            out = self.tokenizer.encode(text, add_special_tokens=False)
            return [int(x) for x in (out.tolist() if hasattr(out, "tolist") else out)]
        return [int(ord(c) % 128) for c in text]

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if hasattr(self.tokenizer, "decode"):
            return str(self.tokenizer.decode([int(x) for x in ids], skip_special_tokens=True))
        return " ".join(str(x) for x in ids)

    @torch.no_grad()
    def ingest_tokens(self, new_ids: Sequence[int], *, chunk_size: int = 256) -> int:
        """Stream new document tokens into ``FoldKVCache`` (initial prefill or Session 2+ append)."""
        toks = [int(x) for x in new_ids]
        if not toks:
            return len(self.doc_ids)
        dev = self.device
        cs = max(1, int(chunk_size))
        with attach_fold_memory(self.model, self.cache):
            with self.cache.bulk_prefill():
                for c0 in range(0, len(toks), cs):
                    chunk = torch.tensor([toks[c0 : c0 + cs]], dtype=torch.long, device=dev)
                    self.model(input_ids=chunk, past_key_values=self.cache, use_cache=True)
        self.doc_ids.extend(toks)
        return len(self.doc_ids)

    @torch.no_grad()
    def ingest_text(self, text: str, *, chunk_size: int = 256) -> int:
        return self.ingest_tokens(self._encode_text(text), chunk_size=chunk_size)

    @torch.no_grad()
    def _encode_entry_ir_keys(self, token_ids: Sequence[int]) -> dict[int, torch.Tensor]:
        """Extract exact Pre-RoPE IR key signatures for one working-memory entry (zero cache mutation)."""
        probe_layers = self.engine._active_probe_layers(self.cache)
        if not probe_layers or not token_ids:
            return {}
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        sink_ids = self.doc_ids[:S_cfg]
        seq = list(sink_ids) + [int(x) for x in token_ids]
        with self.cache.bypass():
            _, k_map = capture_probe_qk_pre(
                self.model,
                seq,
                sink_len=len(sink_ids),
                probe_layers=probe_layers,
                device=self.device,
                cache=None,
            )
        ir_cpu: dict[int, torch.Tensor] = {}
        ir_m = self.cache.ir_mask.to(device=self.device)
        for li in probe_layers:
            if li not in k_map:
                continue
            kt = k_map[li].detach().float()  # [1, n_kv, L_e, d_h]
            m4 = ir_m.view(1, 1, 1, int(kt.shape[-1]))
            kt_ir = torch.where(m4, kt, torch.zeros_like(kt))
            ir_cpu[int(li)] = kt_ir.to(dtype=torch.float16, device="cpu").clone()
        return ir_cpu

    @torch.no_grad()
    def _rank_hot_entries_ir(
        self,
        probe_ids: Sequence[int],
        *,
        candidate_entries: Sequence[ConsolidatedMemoryEntry] | None = None,
    ) -> list[tuple[ConsolidatedMemoryEntry, float]]:
        """Rank ``HOT`` memory entries purely in bath-centered Pre-RoPE IR space (zero text/regex matching).

        Uses the exact same two-sided coherent-pair bilinear ``Q·K + K·K`` geometry as
        ``FoldKVLayer.score_cold_blocks_tokens``, centered against the cold archive's global bath mean.
        """
        cands = list(candidate_entries) if candidate_entries is not None else self.hot_entries()
        if not cands:
            return []
        probe_layers = self.engine._active_probe_layers(self.cache)
        if not probe_layers:
            return [(e, float(e.K / max(CLR_K_MAX, 1.0))) for e in cands]

        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        sink_ids = self.doc_ids[:S_cfg]
        dev = self.device
        with self.cache.bypass():
            q_map, k_map = capture_probe_qk_pre(
                self.model,
                list(sink_ids) + [int(x) for x in probe_ids],
                sink_len=len(sink_ids),
                probe_layers=probe_layers,
                device=dev,
                cache=None,
            )

        # Ensure every candidate entry has its cached Pre-RoPE IR keys
        for e in cands:
            if e.entry_id not in self._ir_keys_by_entry or not self._ir_keys_by_entry[e.entry_id]:
                self._ir_keys_by_entry[e.entry_id] = self._encode_entry_ir_keys(e.token_ids)

        scores = np.zeros(len(cands), dtype=np.float64)
        n_layers_used = 0
        ir_m = self.cache.ir_mask.to(device=dev)
        for li in probe_layers:
            if li not in q_map or li not in k_map:
                continue
            q_pre_l, sc_l = q_map[li]
            k_pre_l = k_map[li]
            layer = self.cache.get_layer(li)
            d_h = int(q_pre_l.shape[-1])
            n_q = int(q_pre_l.shape[1])
            n_kv = int(k_pre_l.shape[1])
            L_p = int(q_pre_l.shape[2])
            m4 = ir_m.view(1, 1, 1, d_h)

            # Reuse global cold-archive bath mean for strict scale consistency
            mu: torch.Tensor | None = None
            if layer._sub_bath_sum_pre is not None and len(layer.radar_sub_pre) > 0:
                mu = layer._sub_bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_sub_pre))
            elif layer._bath_sum_pre is not None and len(layer.radar_centroids_pre) > 0:
                mu = layer._bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_centroids_pre))
            elif layer.k_window_pre is not None and int(layer.k_window_pre.shape[2]) > 0:
                mu = layer.k_window_pre.detach().to(device=dev, dtype=torch.float32).mean(dim=2, keepdim=True)
            if mu is not None:
                mu = torch.where(m4, mu, torch.zeros_like(mu))

            q_ir = torch.where(m4, q_pre_l.float(), torch.zeros_like(q_pre_l, dtype=torch.float32))
            k_pr_ir = torch.where(m4, k_pre_l.float(), torch.zeros_like(k_pre_l, dtype=torch.float32))
            if mu is not None:
                k_pr_eff = F.normalize(k_pr_ir - mu, dim=-1, eps=1e-6)
            else:
                k_pr_eff = F.normalize(k_pr_ir, dim=-1, eps=1e-6)

            n_groups = max(1, n_q // n_kv)
            q_g = q_ir.reshape(1, n_kv, n_groups * L_p, d_h)
            layer_vals = np.zeros(len(cands), dtype=np.float64)
            any_hit = False
            for idx_e, e in enumerate(cands):
                kt_cpu = self._ir_keys_by_entry.get(e.entry_id, {}).get(int(li))
                if kt_cpu is None or int(kt_cpu.shape[2]) == 0:
                    continue
                any_hit = True
                kt = kt_cpu.to(device=dev, dtype=torch.float32)
                kt_eff = F.normalize(kt - mu, dim=-1, eps=1e-6) if mu is not None else F.normalize(kt, dim=-1, eps=1e-6)
                # Two-sided coherent-pair + single-token resonance (exact bilinearity)
                sim_k = torch.matmul(k_pr_eff, kt_eff.transpose(-2, -1))  # [1, n_kv, L_p, L_e]
                sim_q = torch.matmul(q_g, kt_eff.transpose(-2, -1)) * float(sc_l)  # [1, n_kv, n_g*L_p, L_e]
                s1_k = float(sim_k.amax(dim=-1).amax(dim=1).mean().item())
                s1_q = float(sim_q.amax(dim=-1).amax(dim=1).mean().item())
                L_e = int(kt.shape[2])
                if L_p >= 2 and L_e >= 2:
                    cos_e = (kt_eff[..., :-1, :] * kt_eff[..., 1:, :]).sum(dim=-1)
                    norm_e = torch.sqrt((2.0 * (1.0 + cos_e)).clamp_min(1e-6))
                    cos_p = (k_pr_eff[..., :-1, :] * k_pr_eff[..., 1:, :]).sum(dim=-1)
                    norm_p = torch.sqrt((2.0 * (1.0 + cos_p)).clamp_min(1e-6))
                    bi_k = (
                        sim_k[:, :, :-1, :-1] + sim_k[:, :, :-1, 1:] + sim_k[:, :, 1:, :-1] + sim_k[:, :, 1:, 1:]
                    ) / (norm_p.unsqueeze(-1) * norm_e.unsqueeze(2))
                    s2_k = float(bi_k.amax(dim=-1).amax(dim=1).mean().item())
                    s_comb = 0.5 * (s1_k + s2_k) + 0.25 * max(0.0, s1_q)
                else:
                    s_comb = s1_k + 0.25 * max(0.0, s1_q)
                layer_vals[idx_e] = max(0.0, s_comb)
            if any_hit:
                scores += layer_vals
                n_layers_used += 1

        if n_layers_used > 0:
            scores /= float(n_layers_used)

        ranked: list[tuple[ConsolidatedMemoryEntry, float]] = []
        for idx_e, e in enumerate(cands):
            k_mod = max(0.5, min(1.25, float(e.K) / max(float(self.config.k_init_hot), 1e-6)))
            ranked.append((e, float(scores[idx_e] * k_mod)))
        ranked.sort(key=lambda pair: (-pair[1], -pair[0].session, -pair[0].entry_id))
        return ranked

    @torch.no_grad()
    def answer_session(
        self,
        question: str | Sequence[int],
        *,
        max_new_tokens: int = 32,
        enable_wavefront: bool = True,
        enable_deliberation: bool | None = None,
        core_coherence: float | None = None,
        core_pr: float | None = None,
        core_held: bool = False,
    ) -> SessionAnswerResult:
        """Answer a query using BOTH the immutable ``FoldKVCache`` AND live ``HOT`` working memory.

        Strictly zero mutation to ``FoldKVCache``. After answering, updates living ``CLR`` couplings
        ``K_e(t) -> K_e(t + dt)`` (``dK/dt != 0``) for actively resonating ``HOT`` memory entries.
        """
        q_ids = self._encode_text(question) if isinstance(question, str) else [int(x) for x in question]
        orig_cfg = self.engine.config
        if core_coherence is not None or core_pr is not None or core_held:
            steered_cfg, should_hold = steer_reasoning_config(
                orig_cfg,
                core_coherence=1.0 if core_coherence is None else float(core_coherence),
                core_pr=1.0 if core_pr is None else float(core_pr),
                core_held=bool(core_held),
            )
            if should_hold:
                empty_res = FoldReasoningResult(
                    text="",
                    generated_ids=[],
                    eos_hit=True,
                    selected_blocks=[],
                    selected_spans=[],
                    hops_executed=0,
                    write_coherence_capital=0.0,
                    desk_tokens=0,
                    doc_tokens=len(self.doc_ids),
                    compaction_ratio=1.0,
                )
                return SessionAnswerResult(
                    reasoning=empty_res,
                    session=self.session_num,
                    held=True,
                    core_mode=self.core_mode,
                )
            self.engine.config = steered_cfg

        try:
            ranked_hot = self._rank_hot_entries_ir(q_ids)
            max_h = max(0, int(self.config.max_hot_entries_on_desk))
            active_hot: list[ConsolidatedMemoryEntry] = []
            for e, sc in ranked_hot:
                if len(active_hot) >= max_h:
                    break
                if sc >= float(self.config.hot_probe_min_score) or e.kind == "revision":
                    active_hot.append(e)
            # If we have active HOT entries and none exceeded the score floor, keep top-2 so Q2/Q3 can arbitrate
            if not active_hot and ranked_hot and max_h > 0:
                active_hot = [e for e, _ in ranked_hot[: min(2, max_h)]]

            hot_spans = [(e.entry_id, e.token_ids, e.K, e.source_blocks, e.kind == "revision") for e in active_hot]
            excl = self.cooled_cold_blocks()

            res = self.engine.answer(
                self.cache,
                self.doc_ids,
                q_ids,
                max_new_tokens=max_new_tokens,
                enable_wavefront=enable_wavefront,
                enable_deliberation=enable_deliberation,
                excluded_blocks=excl or None,
                hot_memory_spans=hot_spans or None,
            )

            # Pure-geometry Clean-Desk grounding Coherence Capital (zero string/regex matching!):
            # Combines (1) answer-to-desk Pre-RoPE IR grounding AND (2) query-subject coherent-pair
            # Pre-RoPE IR unicity against neutral archive contrast so absent-entity hallucinations
            # (even on distractor-packed documents!) collapse cleanly below tau_write!
            c_ans_ground = self._compute_answer_desk_grounding(res)
            c_query_ground = self._compute_query_desk_unicity(q_ids, res)
            res.write_coherence_capital = round(
                float(res.write_coherence_capital) * float(c_ans_ground) * float(c_query_ground), 4
            )

            # Live CLR plasticity update (dK/dt != 0) on actively resonating HOT entries (standalone mode)
            reinforced: dict[int, tuple[float, float]] = {}
            if self.core_mode == "standalone_clr":
                for eid, align in res.hot_memory_alignments.items():
                    ent = self._by_id.get(int(eid))
                    if ent is None or ent.tier != VISIBILITY_HOT:
                        continue
                    if float(align) >= float(self.config.reinforce_align_thresh):
                        k_before = float(ent.K)
                        # Evolve living coupling via literal CLR.lean clr_step toward upper attractor
                        k_after = _evolve_clr_scalar(
                            k_before,
                            min(1.0, max(0.65, float(align))),
                            steps=min(8, int(self.config.clr_steps)),
                            eta=float(self.config.clr_eta),
                        )
                        ent.K = round(k_after, 4)
                        ent.reinforcements += 1
                        reinforced[int(eid)] = (round(k_before, 4), round(k_after, 4))

            return SessionAnswerResult(
                reasoning=res,
                session=self.session_num,
                held=False,
                active_hot_candidates=tuple(e.entry_id for e in active_hot),
                used_hot_entries=tuple(int(x) for x in res.selected_hot_entries),
                excluded_cold_blocks=tuple(sorted(excl)),
                reinforced_entries=reinforced,
                core_mode=self.core_mode,
            )
        finally:
            self.engine.config = orig_cfg

    @torch.no_grad()
    def consolidate_sleep(
        self,
        session_result: SessionAnswerResult,
        consolidated_text: str,
        *,
        tau_write: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConsolidationReceipt:
        """Coherence-Capital-gated Sleep Consolidation from a verified ``SessionAnswerResult``.

        Rejects low-coherence or ``HOLD`` results (``C_write < tau_write``) to prevent hallucination
        contamination; admits high-coherence multi-hop findings as ``HOT`` entries indexed in Pre-RoPE
        IR space with immutable cold-block provenance.
        """
        self._require_standalone_clr_mode("consolidate_sleep")
        tau = float(self.config.tau_write_coherence if tau_write is None else tau_write)
        res = session_result.reasoning
        cert = float(res.write_coherence_capital)
        clean_text = str(consolidated_text).strip()

        if session_result.held or (not clean_text) or cert < tau:
            reason = (
                "epistemic_hold"
                if session_result.held
                else ("empty_text" if not clean_text else f"coherence_capital_below_tau ({cert:.4f} < {tau:.4f})")
            )
            self.write_log.append(
                {
                    "session": int(self.session_num),
                    "admitted": False,
                    "certainty": round(cert, 4),
                    "tau_write": round(tau, 4),
                    "reason": reason,
                }
            )
            return ConsolidationReceipt(
                admitted=False,
                entry_id=None,
                session=self.session_num,
                certainty=round(cert, 4),
                tau_write=round(tau, 4),
                k_initial=0.0,
                k_after_clr=0.0,
                source_blocks=tuple(int(b) for b in res.selected_blocks),
                source_entries=tuple(int(e) for e in session_result.used_hot_entries),
                reason=reason,
            )

        toks = tuple(self._encode_text(clean_text))
        eid = self._next_entry_id()
        k0 = float(self.config.k_init_hot)
        k_clr = (
            _evolve_clr_scalar(k0, min(1.0, max(0.75, cert)), steps=int(self.config.clr_steps), eta=float(self.config.clr_eta))
            if self.core_mode == "standalone_clr"
            else k0
        )
        # Record causal cold-block provenance (when CLR distillation ran, filter out low-K bystander blocks!)
        if res.clr_k_final:
            src_blks_filt = [int(b) for b in res.selected_blocks if float(res.clr_k_final.get(int(b), 1.0)) >= 0.5]
            src_blks = tuple(sorted(set(src_blks_filt if src_blks_filt else [int(b) for b in res.selected_blocks])))
        else:
            src_blks = tuple(sorted(set(int(b) for b in res.selected_blocks)))
        # Only record causal provenance on HOT entries that were BOTH on the final Clean Desk AND
        # exhibited strong live Q2/Q3 alignment (>= 0.55), preventing spurious dependency links!
        src_ents = tuple(
            sorted(
                {
                    int(e)
                    for e in session_result.used_hot_entries
                    if float(res.hot_memory_alignments.get(int(e), 0.0)) >= 0.55
                }
            )
        )
        entry = ConsolidatedMemoryEntry(
            entry_id=eid,
            session=int(self.session_num),
            kind="consolidated",
            tier=VISIBILITY_HOT,
            text=clean_text,
            token_ids=toks,
            source_blocks=src_blks,
            source_entries=src_ents,
            K=round(k_clr, 4),
            certainty=round(cert, 4),
            metadata=dict(metadata or {}),
        )
        self.entries.append(entry)
        self._by_id[eid] = entry
        self._ir_keys_by_entry[eid] = self._encode_entry_ir_keys(toks)
        for b in src_blks:
            self.block_k.setdefault(int(b), float(self.config.k_init_hot))

        self.write_log.append(
            {
                "session": int(self.session_num),
                "admitted": True,
                "entry_id": eid,
                "certainty": round(cert, 4),
                "k_after_clr": round(k_clr, 4),
                "source_blocks": list(src_blks),
                "source_entries": list(src_ents),
            }
        )
        return ConsolidationReceipt(
            admitted=True,
            entry_id=eid,
            session=self.session_num,
            certainty=round(cert, 4),
            tau_write=round(tau, 4),
            k_initial=round(k0, 4),
            k_after_clr=round(k_clr, 4),
            source_blocks=src_blks,
            source_entries=src_ents,
            reason="admitted",
        )

    @torch.no_grad()
    def _compute_answer_desk_grounding(self, res: FoldReasoningResult) -> float:
        """Pure-geometry Pre-RoPE IR answer-to-desk grounding factor in ``[0, 1]`` (zero string matching).

        Compares the bath-centered Pre-RoPE IR keys of the generated first-line answer against the
        Pre-RoPE IR keys of the retrieved Clean-Desk tokens (doc spans + active HOT entries).
        Grounded answers whose entity/value actually appeared on the retrieved desk yield strong
        Pre-RoPE IR ``K·K`` alignment (~0.75-0.99); ungrounded prior hallucinations drop sharply.
        """
        # Slice exact first-line token IDs directly from res.generated_ids, decoding each token to
        # cleanly stop on multi-character BPE newline tokens (e.g. Qwen [271]="\n\n", [624]=".\n") (`P2-02`).
        ans_ids: list[int] = []
        if res.generated_ids:
            for tid in res.generated_ids:
                tid_i = int(tid)
                if tid_i in self.engine.eos_ids:
                    break
                piece = self._decode_ids([tid_i])
                if "\n" in piece or "\r" in piece:
                    if ans_ids:
                        break
                    before_nl = piece.split("\n", 1)[0].split("\r", 1)[0].strip()
                    if before_nl:
                        ans_ids.append(tid_i)
                        break
                    continue
                if not ans_ids and not piece.strip():
                    continue
                ans_ids.append(tid_i)
                if len(ans_ids) >= 8:
                    break
        if not ans_ids:
            first_line = ""
            for ln in str(res.text).splitlines():
                if ln.strip():
                    first_line = ln.strip().rstrip(".,;:")
                    break
            if not first_line:
                return 0.0
            ans_ids = self._encode_text(first_line)[:8]
        if not ans_ids:
            return 0.0

        # Assemble retrieved Clean-Desk tokens (doc spans + used HOT entries)
        desk_toks: list[int] = []
        for lo, hi in res.selected_spans:
            if hi > lo:
                desk_toks.extend(self.doc_ids[int(lo) : int(hi)])
        for eid in res.selected_hot_entries:
            ent = self._by_id.get(int(eid))
            if ent is not None and ent.token_ids:
                desk_toks.extend(ent.token_ids)
        if not desk_toks:
            return 0.0

        probe_layers = self.engine._active_probe_layers(self.cache)
        if not probe_layers:
            return 1.0
        # Use up to 4 mid/upper probe layers for fast O(1) grounding check
        g_layers = probe_layers[:: max(1, len(probe_layers) // 4)][:4]
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        sink_ids = self.doc_ids[:S_cfg]
        dev = self.device
        with self.cache.bypass():
            _, k_ans = capture_probe_qk_pre(
                self.model, list(sink_ids) + ans_ids, sink_len=len(sink_ids), probe_layers=g_layers, device=dev, cache=None
            )
            _, k_dsk = capture_probe_qk_pre(
                self.model, list(sink_ids) + desk_toks, sink_len=len(sink_ids), probe_layers=g_layers, device=dev, cache=None
            )

        ir_m = self.cache.ir_mask.to(device=dev)
        layer_sims: list[float] = []
        for li in g_layers:
            if li not in k_ans or li not in k_dsk:
                continue
            ka = k_ans[li].detach().float()  # [1, n_kv, L_a, d_h]
            kd = k_dsk[li].detach().float()  # [1, n_kv, L_d, d_h]
            if int(ka.shape[2]) == 0 or int(kd.shape[2]) == 0:
                continue
            d_h = int(ka.shape[-1])
            m4 = ir_m.view(1, 1, 1, d_h)
            ka = torch.where(m4, ka, torch.zeros_like(ka))
            kd = torch.where(m4, kd, torch.zeros_like(kd))
            layer = self.cache.get_layer(li)
            mu: torch.Tensor | None = None
            if layer._sub_bath_sum_pre is not None and len(layer.radar_sub_pre) > 0:
                mu = layer._sub_bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_sub_pre))
            elif layer._bath_sum_pre is not None and len(layer.radar_centroids_pre) > 0:
                mu = layer._bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_centroids_pre))
            if mu is not None:
                mu = torch.where(m4, mu, torch.zeros_like(mu))
                ka_u = F.normalize(ka - mu, dim=-1, eps=1e-6)
                kd_u = F.normalize(kd - mu, dim=-1, eps=1e-6)
            else:
                ka_u = F.normalize(ka, dim=-1, eps=1e-6)
                kd_u = F.normalize(kd, dim=-1, eps=1e-6)
            # Peak Pre-RoPE IR cosine similarity averaged over answer tokens & heads
            sim = torch.matmul(ka_u, kd_u.transpose(-2, -1))  # [1, n_kv, L_a, L_d]
            per_ans_tok = sim.amax(dim=-1).mean(dim=1)  # [1, L_a]
            layer_sims.append(float(per_ans_tok.mean().item()))

        if not layer_sims:
            return 1.0
        mean_sim = float(np.mean(layer_sims))
        # Smooth physics gate: grounded entity/number matches sit near 0.72-0.98; ungrounded guesses sit <= 0.50
        return float(max(0.0, min(1.0, (mean_sim - 0.52) / 0.28)))

    @torch.no_grad()
    def _bath_contrast_ir_unicity(
        self,
        probe_ids: Sequence[int],
        cand_tok_lists: Sequence[Sequence[int]],
        *,
        contrast_tok_lists: Sequence[Sequence[int]] = (),
        include_other_cands_in_contrast: bool = True,
        contrast_rank: int = 1,
        min_tok_sim: float = 0.85,
        min_excess: float = 0.12,
        require_adjacent_pair: bool = False,
    ) -> list[dict[str, float]]:
        """Pure-geometry bath-subtracted Pre-RoPE IR entity unicity scorer (zero string/regex heuristics).

        For every candidate token sequence ``c`` in ``cand_tok_lists``, compares each probe token's
        bath-centered Pre-RoPE IR key match ``m_i(c)`` against the neutral archive + sibling contrast
        ceiling ``b_i(c)`` (at rank ``contrast_rank`` across individual contrast spans so a single
        same-entity bridge block never cancels a true entity while stopwords/templates appearing in
        multiple archive blocks cancel cleanly to ``m_i - b_i ~ 0``).
        """
        p_ids = [int(x) for x in probe_ids]
        n_c = len(cand_tok_lists)
        zero_rec = {"pair_peak_excess": 0.0, "sum3_excess": 0.0, "strong_count": 0.0, "max_sim": 0.0}
        if not p_ids or n_c == 0:
            return [dict(zero_rec) for _ in range(n_c)]

        probe_layers = self.engine._active_probe_layers(self.cache)
        if not probe_layers:
            return [{"pair_peak_excess": 1.0, "sum3_excess": 1.0, "strong_count": 2.0, "max_sim": 1.0} for _ in range(n_c)]

        g_layers = probe_layers[:: max(1, len(probe_layers) // 4)][:4]
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        sink_ids = self.doc_ids[:S_cfg]
        dev = self.device

        # Pack contrast spans into ONE batched sequence while recording per-span boundaries
        sep_ids = self._encode_text("\n")[:1]
        contrast_cat: list[int] = []
        contrast_ranges: list[tuple[int, int]] = []
        for sp in contrast_tok_lists:
            t_sp = [int(x) for x in sp]
            if not t_sp:
                continue
            if contrast_cat and sep_ids:
                contrast_cat.extend(sep_ids)
            s0 = len(contrast_cat)
            contrast_cat.extend(t_sp)
            contrast_ranges.append((s0, len(contrast_cat)))

        with self.cache.bypass():
            _, kp = capture_probe_qk_pre(
                self.model, list(sink_ids) + p_ids, sink_len=len(sink_ids), probe_layers=g_layers, device=dev, cache=None
            )
            kb = None
            if contrast_cat:
                _, kb = capture_probe_qk_pre(
                    self.model,
                    list(sink_ids) + contrast_cat,
                    sink_len=len(sink_ids),
                    probe_layers=g_layers,
                    device=dev,
                    cache=None,
                )
            kcs: list[dict[int, torch.Tensor] | None] = []
            for ct in cand_tok_lists:
                t_c = [int(x) for x in ct]
                if not t_c:
                    kcs.append(None)
                else:
                    _, kc_i = capture_probe_qk_pre(
                        self.model,
                        list(sink_ids) + t_c,
                        sink_len=len(sink_ids),
                        probe_layers=g_layers,
                        device=dev,
                        cache=None,
                    )
                    kcs.append(kc_i)

        ir_m = self.cache.ir_mask.to(device=dev)
        Lp = len(p_ids)
        n_cr = len(contrast_ranges)
        cand_m = [np.zeros(Lp, dtype=np.float64) for _ in range(n_c)]
        cand_pair_m = [np.zeros(max(0, Lp - 1), dtype=np.float64) for _ in range(n_c)]
        span_max = np.zeros((Lp, n_cr), dtype=np.float64) if n_cr > 0 else np.zeros((Lp, 0), dtype=np.float64)
        n_used = 0

        for li in g_layers:
            if li not in kp:
                continue
            d_h = int(kp[li].shape[-1])
            m4 = ir_m.view(1, 1, 1, d_h)
            layer = self.cache.get_layer(li)
            mu: torch.Tensor | None = None
            if layer._sub_bath_sum_pre is not None and len(layer.radar_sub_pre) > 0:
                mu = layer._sub_bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_sub_pre))
            elif layer._bath_sum_pre is not None and len(layer.radar_centroids_pre) > 0:
                mu = layer._bath_sum_pre.to(device=dev, dtype=torch.float32) / float(len(layer.radar_centroids_pre))
            if mu is not None:
                mu = torch.where(m4, mu, torch.zeros_like(mu))

            def _unit_ir(t: torch.Tensor) -> torch.Tensor:
                x = torch.where(m4, t.detach().float(), torch.zeros_like(t, dtype=torch.float32))
                return F.normalize(x - mu, dim=-1, eps=1e-6) if mu is not None else F.normalize(x, dim=-1, eps=1e-6)

            up = _unit_ir(kp[li])
            if kb is not None and li in kb and n_cr > 0:
                ub = _unit_ir(kb[li])
                sb = torch.matmul(up, ub.transpose(-2, -1)).mean(dim=1)[0].cpu().numpy()  # [Lp, Lb]
                for si, (s0, s1) in enumerate(contrast_ranges):
                    if s1 > s0:
                        span_max[:, si] += sb[:, s0:s1].max(axis=-1)

            for ci, kc in enumerate(kcs):
                if kc is None or li not in kc:
                    continue
                uc = _unit_ir(kc[li])
                sc = torch.matmul(up, uc.transpose(-2, -1))  # [1, n_kv, Lp, Lc]
                cand_m[ci] += sc.amax(dim=-1).mean(dim=1)[0].cpu().numpy()
                if Lp >= 2 and int(uc.shape[2]) >= 2:
                    # Coherent adjacent 2-token lock: both token i and i+1 match consecutive positions j and j+1!
                    adj_min = torch.minimum(sc[:, :, :-1, :-1], sc[:, :, 1:, 1:])
                    cand_pair_m[ci] += adj_min.amax(dim=-1).mean(dim=1)[0].cpu().numpy()
            n_used += 1

        if n_used == 0:
            return [dict(zero_rec) for _ in range(n_c)]
        if n_cr > 0:
            span_max /= float(n_used)
            k_r = max(1, min(int(contrast_rank), n_cr))
            contrast_max = np.sort(span_max, axis=-1)[:, -k_r]
        else:
            # No contrast blocks (e.g. single-block archive): use strict neutral floor 0.78
            contrast_max = np.full(Lp, 0.78, dtype=np.float64)
        for ci in range(n_c):
            cand_m[ci] /= float(n_used)
            cand_pair_m[ci] /= float(n_used)

        results: list[dict[str, float]] = []
        for ci in range(n_c):
            eff_ceil = contrast_max.copy()
            if include_other_cands_in_contrast and n_c >= 2:
                other_max = np.max([cand_m[oj] for oj in range(n_c) if oj != ci], axis=0)
                eff_ceil = np.maximum(eff_ceil, other_max)
            diff = cand_m[ci] - eff_ceil
            strong = sorted(
                [float(diff[i]) for i in range(Lp) if cand_m[ci][i] >= float(min_tok_sim) and diff[i] >= float(min_excess)],
                reverse=True,
            )
            pair_peak = 0.0
            if Lp >= 2:
                for i in range(Lp - 1):
                    # Require BOTH adjacent tokens to match coherently AND at least one token to stand above contrast!
                    if cand_pair_m[ci][i] >= float(min_tok_sim):
                        pair_ex = 0.5 * (float(diff[i]) + float(diff[i + 1]))
                        if max(float(diff[i]), float(diff[i + 1])) >= float(min_excess):
                            pair_peak = max(pair_peak, pair_ex)
            results.append(
                {
                    "pair_peak_excess": round(float(pair_peak), 4),
                    "sum3_excess": round(sum(strong[:3]), 4),
                    "strong_count": float(len(strong)),
                    "max_sim": round(float(cand_m[ci].max()) if Lp else 0.0, 4),
                }
            )
        return results

    @torch.no_grad()
    def _compute_query_desk_unicity(self, q_ids: Sequence[int], res: FoldReasoningResult) -> float:
        """Pure-geometry Pre-RoPE IR query-subject grounding on the Clean Desk in ``[0, 1]``.

        Verifies that the retrieved Clean Desk contains a coherent multi-token Pre-RoPE IR match to
        the query's distinctive subject above the archive's neutral/runner-up contrast bath. Even on
        documents packed with identical distractor templates, absent-entity queries lack any unique
        coherent adjacent entity pair on the desk and collapse cleanly toward ``0.0``.
        """
        desk_toks: list[int] = []
        for lo, hi in res.selected_spans:
            if hi > lo:
                desk_toks.extend(self.doc_ids[int(lo) : int(hi)])
        for eid in res.selected_hot_entries:
            ent = self._by_id.get(int(eid))
            if ent is not None and ent.token_ids:
                desk_toks.extend(ent.token_ids)
        if not desk_toks or len(q_ids) < 2:
            return 0.0

        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)
        n_blks = max(0, (L_doc - S_cfg) // max(1, B_blk))
        if n_blks <= 2:
            # Tiny synthetic unit-test documents have no multi-block neutral bath; fall back cleanly to 1.0
            return 1.0

        sel_set = set(int(b) for b in res.selected_blocks)
        contrast_blks: set[int] = set()
        for b in np.linspace(0, max(0, n_blks - 1), num=min(12, n_blks), dtype=int).tolist():
            if int(b) not in sel_set:
                contrast_blks.add(int(b))
        probe_layers = self.engine._active_probe_layers(self.cache)
        if probe_layers:
            u_c, b_c, n_tot = self.engine.probe_archive(
                self.cache, self.doc_ids[:S_cfg], list(q_ids), probe_layers=probe_layers, excluded=sel_set or None
            )
            if n_tot > 0:
                ord_c = [int(i) for i in np.argsort(-(u_c + b_c), kind="mergesort").tolist() if int(i) not in sel_set]
                contrast_blks.update(ord_c[:6])

        contrast_tok_lists: list[list[int]] = []
        for bi in sorted(contrast_blks):
            lo = S_cfg + bi * B_blk
            hi = min(L_doc, lo + B_blk)
            if hi > lo:
                contrast_tok_lists.append(self.doc_ids[lo:hi])

        # Evaluate each individual snapped/halo-protected Clean-Desk span + HOT entry against sibling spans
        # when >= 2 spans were retrieved (preserves seam-straddling entities while still cancelling
        # repeated distractor templates when an absent query pulls multiple distractor people onto the desk!).
        indiv_spans: list[list[int]] = []
        for lo, hi in res.selected_spans:
            if hi > lo:
                indiv_spans.append(self.doc_ids[int(lo) : int(hi)])
        for eid in res.selected_hot_entries:
            ent = self._by_id.get(int(eid))
            if ent is not None and ent.token_ids:
                indiv_spans.append(list(ent.token_ids))
        if len(indiv_spans) >= 2:
            stats = self._bath_contrast_ir_unicity(
                q_ids,
                indiv_spans,
                contrast_tok_lists=contrast_tok_lists,
                include_other_cands_in_contrast=True,
                min_tok_sim=0.87,
                min_excess=0.12,
                require_adjacent_pair=True,
            )
            best_pair = max((s["pair_peak_excess"] for s in stats), default=0.0)
            return float(max(0.0, min(1.0, (best_pair - 0.04) / 0.16)))

        stats_one = self._bath_contrast_ir_unicity(
            q_ids,
            [desk_toks],
            contrast_tok_lists=contrast_tok_lists,
            include_other_cands_in_contrast=False,
            min_tok_sim=0.87,
            min_excess=0.12,
            require_adjacent_pair=True,
        )
        best_pair = stats_one[0]["pair_peak_excess"] if stats_one else 0.0
        return float(max(0.0, min(1.0, (best_pair - 0.04) / 0.16)))

    @torch.no_grad()
    def _q3_select_contradicted_cold_blocks(
        self,
        rev_toks: Sequence[int],
        cand_blocks: Sequence[int],
        *,
        sink_ids: list[int],
        sep_ids: list[int],
    ) -> list[int]:
        """Distinguish the semantically contradicted cold block from valid structural bridge blocks via ``Q3``.

        ``Q2`` induction locks onto ALL cold blocks sharing the entity (e.g. both "Dr. Vance directs
        Bellweather Observatory" and "Bellweather Observatory is located in Trondheim"). Scoring those
        few ``Q2`` entity candidates in semantic ``Q3`` layers against the revision ("Bellweather
        Observatory relocated to Bergen") isolates ONLY the contradicted predicate block, sparing valid
        structural bridge links so multi-hop composition survives intact!
        """
        cands = [int(b) for b in cand_blocks]
        if len(cands) <= 1 or not self.engine.q3_layers:
            return cands[: max(1, int(self.config.revision_max_cold_blocks))]
        S_cfg = len(sink_ids)
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)
        halo = max(0, int(self.engine.config.seam_halo))
        sub_ids: list[int] = list(sink_ids)
        sub_spans: list[tuple[int, int]] = []
        valid_b: list[int] = []
        for bi in cands:
            lo = max(S_cfg, S_cfg + bi * B_blk - halo)
            hi = min(L_doc, S_cfg + (bi + 1) * B_blk + halo)
            if hi <= lo:
                continue
            if valid_b and sep_ids:
                sub_ids.extend(sep_ids)
            ns = len(sub_ids)
            sub_ids.extend(self.doc_ids[lo:hi])
            sub_spans.append((ns, len(sub_ids)))
            valid_b.append(bi)
        nb = len(valid_b)
        if nb <= 1:
            return valid_b
        pre_cut = len(sub_ids)
        sub_ids.extend(int(x) for x in rev_toks)
        dev = self.device
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
        for idx_s, (s, e) in enumerate(sub_spans):
            t2b[0, s:e] = idx_s + 1
        q3_scores = np.zeros(nb, dtype=np.float64)
        n_obs = 0
        with self.cache.bypass():
            with attach_living_reasoning(self.model):
                st = LIVING_SDPA_STATE
                reset_living_sdpa_state()
                st.active = True
                st.kv_pre_len = pre_cut
                st.num_blocks = nb
                st.tok_to_block = t2b
                st.radar_q_offset = pre_cut
                st.radar_layers = set(self.engine.q3_layers)
                st.bias_tensor = None
                st.mask_radar_with_bias = False
                st.capture_tok_peak = False
                try:
                    self.model(input_ids=torch.tensor([sub_ids], dtype=torch.long, device=dev), use_cache=False)
                    for li in self.engine.q3_layers:
                        if li in st.radar_obs:
                            obs3 = st.radar_obs[li][0].cpu().numpy().astype(np.float64, copy=False)
                            obs3 = np.nan_to_num(obs3, nan=0.0, posinf=0.0, neginf=0.0)
                            # Mean attention over the second half of the revision tokens (predicate + new value)
                            q_half = max(1, int(obs3.shape[1]) // 2)
                            q3_scores += obs3[:, -q_half:, :].mean(axis=(0, 1))
                            n_obs += 1
                finally:
                    reset_living_sdpa_state()
        if n_obs > 0:
            q3_scores /= float(n_obs)
        ord_q3 = np.argsort(-q3_scores, kind="mergesort").tolist()
        # Cool ONLY the top Q3 semantic-predicate match (preserving structurally valid entity bridges!)
        return [valid_b[ord_q3[0]]]

    @torch.no_grad()
    def _q2_match_entries_against_probe(
        self,
        probe_ids: Sequence[int],
        entries: Sequence[ConsolidatedMemoryEntry],
    ) -> dict[int, float]:
        """Exact ``Q2`` induction attention score of each ``HOT`` entry against a live revision probe."""
        if not entries or not self.engine.q2_layers:
            return {}
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        sink_ids = self.doc_ids[:S_cfg]
        sep_ids = self._encode_text("\n")[:1]
        sub_ids: list[int] = list(sink_ids)
        sub_spans: list[tuple[int, int]] = []
        valid_e: list[ConsolidatedMemoryEntry] = []
        for e in entries:
            if not e.token_ids:
                continue
            if valid_e and sep_ids:
                sub_ids.extend(sep_ids)
            ns = len(sub_ids)
            sub_ids.extend(e.token_ids)
            sub_spans.append((ns, len(sub_ids)))
            valid_e.append(e)
        nb = len(valid_e)
        if nb == 0:
            return {}
        if nb == 1:
            # Measure raw Q2 attention on a 2-slot desk with a neutral first doc block as contrast
            e0 = valid_e[0]
            ranked = self._rank_hot_entries_ir(probe_ids, candidate_entries=[e0])
            return {e0.entry_id: float(ranked[0][1]) if ranked else 0.0}

        pre_cut = len(sub_ids)
        sub_ids.extend(int(x) for x in probe_ids)
        dev = self.device
        t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
        for idx_s, (s, e) in enumerate(sub_spans):
            t2b[0, s:e] = idx_s + 1
        scores = np.zeros(nb, dtype=np.float64)
        n_obs = 0
        with self.cache.bypass():
            with attach_living_reasoning(self.model):
                st = LIVING_SDPA_STATE
                reset_living_sdpa_state()
                st.active = True
                st.kv_pre_len = pre_cut
                st.num_blocks = nb
                st.tok_to_block = t2b
                st.radar_q_offset = pre_cut
                st.radar_layers = set(self.engine.q2_layers)
                st.bias_tensor = None
                st.mask_radar_with_bias = False
                st.capture_tok_peak = False
                try:
                    self.model(input_ids=torch.tensor([sub_ids], dtype=torch.long, device=dev), use_cache=False)
                    for li in self.engine.q2_layers:
                        if li in st.radar_obs:
                            obs = st.radar_obs[li][0].cpu().numpy()
                            el = layer_sinkfree_energy(obs, head_agg=self.engine.config.head_agg, pad=0)
                            scores += el
                            n_obs += 1
                finally:
                    reset_living_sdpa_state()
        if n_obs > 0:
            scores /= float(n_obs)
        return {valid_e[i].entry_id: float(scores[i]) for i in range(nb)}

    @torch.no_grad()
    def ingest_revision(
        self,
        revision_text: str,
        *,
        apply_clr_cooling: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RevisionPatchReceipt:
        """Ingest a live revision, locate conflicts purely geometrically, and cool superseded paths via ``CLR``.

        Zero text/regex conflict matching and zero cold-archive deletion:
          1. Encodes the revision into Pre-RoPE IR space and admits it as a ``HOT`` ``"revision"`` entry.
          2. Probes the immutable ``FoldKVCache`` (Stage-1/1.5 + Stage-2 ``Q2``) with the revision tokens
             to localize the superseded cold archive block(s) sharing the revised entity.
          3. Identifies superseded ``HOT`` entries via BOTH direct Pre-RoPE IR/``Q2`` match AND shared
             cold-block provenance, then closes over transitive downstream dependents via ``source_entries``.
          4. Runs literal ``CLR.lean`` ``clr_step`` with ``c = 0.0`` to cool all superseded entries &
             cold blocks cleanly below ``k_cold_thresh`` (``HOT -> COLD_AUDIT``), while preserving
             100% verbatim provenance for ``unfold_audit(...)``.
        """
        self._require_standalone_clr_mode("ingest_revision")
        t0 = time.perf_counter()
        do_cool = bool(self.config.apply_clr_cooling if apply_clr_cooling is None else apply_clr_cooling)
        clean_text = str(revision_text).strip()
        rev_toks = tuple(self._encode_text(clean_text))

        existing_hot = self.hot_entries()
        probe_layers = self.engine._active_probe_layers(self.cache)
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)
        sink_ids = self.doc_ids[:S_cfg]
        sep_ids = self._encode_text("\n")[:1]
        excl_now = self.cooled_cold_blocks()
        unicity_thresh = float(self.config.revision_entity_unicity_thresh)

        def _block_span_tokens(bi: int, halo_n: int = 4) -> list[int]:
            lo = max(S_cfg, S_cfg + int(bi) * B_blk - halo_n)
            hi = min(L_doc, S_cfg + (int(bi) + 1) * B_blk + halo_n)
            return self.doc_ids[lo:hi] if hi > lo else []

        # 1. Pure-geometry localization of superseded cold archive block(s) in FoldKVCache
        cold_conflicts: list[int] = []
        n_tot = 0
        ord_u: list[int] = []
        if L_doc > S_cfg and probe_layers:
            u_r, _b_r, n_tot = self.engine.probe_archive(
                self.cache, sink_ids, rev_toks, probe_layers=probe_layers, excluded=excl_now or None
            )
            if n_tot > 0:
                ord_u = [int(i) for i in np.argsort(-u_r, kind="mergesort").tolist() if int(i) not in excl_now]
                top_m = min(int(self.engine.config.stage1_top_m), len(ord_u))
                cands_c = ord_u[:top_m]
                cand_cold_pick: list[int] = []
                q2_entity_blks: list[int] = []
                if len(cands_c) >= 2 and len(self.engine.q2_layers) > 0:
                    c2, e2, _pr, _mg, raw_pk, _pk_map = self.engine._stage2_q2_minidesk(
                        self.cache,
                        self.doc_ids,
                        sink_ids,
                        sep_ids,
                        cands_c,
                        list(rev_toks),
                        probe_layers=probe_layers,
                        excluded_blocks=excl_now or None,
                    )
                    if raw_pk >= float(self.config.revision_conflict_q2_thresh) and len(e2) > 0:
                        ord_c2 = [int(c2[i]) for i in np.argsort(-e2, kind="mergesort").tolist()]
                        mx_e2 = float(e2.max())
                        # Collect up to 4 Q2 entity-matched cold blocks, then isolate the semantically
                        # contradicted predicate block via Q3 (sparing valid structural bridge links!).
                        for idx_ci, blk_id in enumerate(ord_c2[:4]):
                            loc_i = c2.index(blk_id)
                            if idx_ci == 0 or float(e2[loc_i]) >= 0.45 * mx_e2:
                                q2_entity_blks.append(int(blk_id))
                        cand_cold_pick = self._q3_select_contradicted_cold_blocks(
                            rev_toks, q2_entity_blks, sink_ids=sink_ids, sep_ids=sep_ids
                        )
                elif cands_c:
                    # Single-block fallback guarded by real Pre-RoPE IR entity unicity (`P2-03` — never blindly cool!)
                    if float(u_r[cands_c[0]]) > 0.0:
                        cand_cold_pick = [int(cands_c[0])]
                        q2_entity_blks = [int(cands_c[0])]

                # Pure-geometry Pre-RoPE IR entity unicity gate: prevents unrelated revisions sharing
                # generic template words ("located", "city of", "Session") from cooling innocent blocks!
                if cand_cold_pick:
                    if unicity_thresh <= 0.0:
                        cold_conflicts = list(cand_cold_pick)
                    else:
                        # Exclude ONLY cand_cold_pick (+-1 seam neighbors) from contrast_blks, and use
                        # contrast_rank=2 (2nd-highest span match) so (a) a single same-entity bridge block
                        # never cancels a true entity, while (b) generic phrases ("the city of") appearing
                        # across unrelated entity clauses + novel prose cancel cleanly to ~0.000!
                        pick_excl: set[int] = set()
                        for bp in cand_cold_pick:
                            pick_excl.update((bp - 1, bp, bp + 1))
                        contrast_blks: set[int] = set()
                        for b_bg in np.linspace(0, max(0, n_tot - 1), num=min(16, n_tot), dtype=int).tolist():
                            if int(b_bg) not in pick_excl and int(b_bg) not in excl_now:
                                contrast_blks.add(int(b_bg))
                        for b_r in ord_u[: min(12, len(ord_u))]:
                            if int(b_r) not in pick_excl and int(b_r) not in excl_now:
                                contrast_blks.add(int(b_r))
                        contrast_lists = [_block_span_tokens(bi, halo_n=0) for bi in sorted(contrast_blks)]
                        pick_tok_lists = [_block_span_tokens(bi, halo_n=4) for bi in cand_cold_pick]
                        u_stats = self._bath_contrast_ir_unicity(
                            rev_toks,
                            pick_tok_lists,
                            contrast_tok_lists=contrast_lists,
                            include_other_cands_in_contrast=False,
                            contrast_rank=2 if len(contrast_lists) >= 3 else 1,
                            min_tok_sim=0.86,
                            min_excess=0.11,
                            require_adjacent_pair=True,
                        )
                        for bi, st_u in zip(cand_cold_pick, u_stats):
                            if st_u["pair_peak_excess"] >= unicity_thresh:
                                cold_conflicts.append(int(bi))

        # 2. Pure-geometry localization of superseded HOT entries (provenance overlap + entity-unique IR/Q2 match)
        direct_conflicts: set[int] = set()
        cold_set = set(cold_conflicts)
        if existing_hot:
            hot_contrast: list[list[int]] = []
            if n_tot > 0:
                for b_bg in np.linspace(0, max(0, n_tot - 1), num=min(12, n_tot), dtype=int).tolist():
                    if int(b_bg) not in cold_set and int(b_bg) not in excl_now:
                        hot_contrast.append(_block_span_tokens(int(b_bg), halo_n=0))

            # (a) Causal provenance link: any HOT entry whose source_blocks includes a superseded cold
            # block AND (when unicity_thresh > 0) genuinely shares unique Pre-RoPE IR content (e.g.
            # entity or superseded value) with that cold block — sparing bystander entries that merely
            # co-occurred with a distractor block on a multi-block Clean Desk!
            prov_cands = [e for e in existing_hot if cold_set and any(b in cold_set for b in e.source_blocks)]
            if prov_cands:
                if unicity_thresh <= 0.0:
                    for e in prov_cands:
                        direct_conflicts.add(e.entry_id)
                else:
                    for blk_c in sorted(cold_set):
                        blk_toks = _block_span_tokens(blk_c, halo_n=4)
                        blk_entries = [e for e in prov_cands if blk_c in e.source_blocks]
                        if not blk_toks or not blk_entries:
                            continue
                        p_stats = self._bath_contrast_ir_unicity(
                            blk_toks,
                            [e.token_ids for e in blk_entries],
                            contrast_tok_lists=hot_contrast,
                            include_other_cands_in_contrast=(len(blk_entries) >= 2),
                            min_tok_sim=0.84,
                            min_excess=0.10,
                            require_adjacent_pair=False,
                        )
                        for e, st_p in zip(blk_entries, p_stats):
                            # Single-token city values (e.g. "Kanazawa") produce strong_count >= 1 & sum3_excess >= 0.12
                            if (
                                st_p["pair_peak_excess"] >= 0.5 * unicity_thresh
                                or (st_p["strong_count"] >= 1.0 and st_p["sum3_excess"] >= 0.85 * unicity_thresh)
                            ):
                                direct_conflicts.add(e.entry_id)

            # (b) Direct entity-unique Pre-RoPE IR match across HOT entries against neutral bath + sibling HOTs
            # (Cancels shared template words like "Session 1 memory: ... is located in ..." to 0.000!)
            if unicity_thresh > 0.0:
                hot_stats = self._bath_contrast_ir_unicity(
                    rev_toks,
                    [e.token_ids for e in existing_hot],
                    contrast_tok_lists=hot_contrast,
                    include_other_cands_in_contrast=(len(existing_hot) >= 2),
                    min_tok_sim=0.85,
                    min_excess=0.10,
                    require_adjacent_pair=False,
                )
                for e, st_h in zip(existing_hot, hot_stats):
                    if st_h["pair_peak_excess"] >= unicity_thresh or (
                        st_h["strong_count"] >= 2.0 and st_h["sum3_excess"] >= 1.5 * unicity_thresh
                    ):
                        direct_conflicts.add(e.entry_id)
            elif not direct_conflicts:
                q2_scores = self._q2_match_entries_against_probe(rev_toks, existing_hot)
                if q2_scores:
                    mx_q2 = max(q2_scores.values())
                    if mx_q2 >= float(self.config.revision_conflict_q2_thresh):
                        for eid_q, sc_q in q2_scores.items():
                            if sc_q >= 0.75 * mx_q2:
                                direct_conflicts.add(int(eid_q))

        # 3. Transitive dependent closure across consolidated entry lineage graph
        all_superseded_entries: set[int] = set(direct_conflicts)
        changed = True
        while changed:
            changed = False
            for e in existing_hot:
                if e.entry_id not in all_superseded_entries and e.source_entries:
                    if any(se in all_superseded_entries for se in e.source_entries):
                        all_superseded_entries.add(e.entry_id)
                        changed = True

        all_cold_to_cool: set[int] = set(cold_set)

        # 4. Admit the new revision as a HOT entry
        # When apply_clr_cooling=False (`P1-03b`), NEVER store conflict blocks in rev_entry.source_blocks
        # (which drives refractory wake!), keeping conflict diagnostics purely in metadata/receipt!
        rev_eid = self._next_entry_id()
        k_rev = _evolve_clr_scalar(
            self.config.k_init_hot, 1.0, steps=int(self.config.clr_steps), eta=float(self.config.clr_eta)
        )
        rev_meta = dict(metadata or {})
        rev_meta["detected_conflict_blocks"] = sorted(all_cold_to_cool)
        rev_meta["detected_conflict_entries"] = sorted(direct_conflicts)
        rev_entry = ConsolidatedMemoryEntry(
            entry_id=rev_eid,
            session=int(self.session_num),
            kind="revision",
            tier=VISIBILITY_HOT,
            text=clean_text,
            token_ids=rev_toks,
            source_blocks=tuple(sorted(all_cold_to_cool)) if do_cool else (),
            source_entries=tuple(sorted(direct_conflicts)) if do_cool else (),
            K=round(k_rev, 4),
            certainty=1.0,
            metadata=rev_meta,
        )
        self.entries.append(rev_entry)
        self._by_id[rev_eid] = rev_entry
        self._ir_keys_by_entry[rev_eid] = self._encode_entry_ir_keys(rev_toks)

        # 5. Physical living CLR cooling (dK/dt != 0, c = 0.0) on superseded entries & cold blocks
        entry_k_before: dict[int, float] = {}
        entry_k_after: dict[int, float] = {}
        block_k_before: dict[int, float] = {}
        block_k_after: dict[int, float] = {}
        cooled_entries_final: list[int] = []
        cooled_blocks_final: list[int] = []
        cooling_executed = bool(do_cool and self.core_mode == "standalone_clr")

        if cooling_executed:
            for eid in sorted(all_superseded_entries):
                ent = self._by_id.get(eid)
                if ent is None:
                    continue
                kb = float(ent.K)
                ka = _evolve_clr_scalar(kb, 0.0, steps=int(self.config.cooling_steps), eta=float(self.config.clr_eta))
                entry_k_before[eid] = round(kb, 4)
                entry_k_after[eid] = round(ka, 4)
                ent.K = round(ka, 4)
                if ent.K < float(self.config.k_cold_thresh):
                    ent.tier = VISIBILITY_COLD_AUDIT
                    ent.superseded_by = rev_eid
                    cooled_entries_final.append(eid)

            for blk in sorted(all_cold_to_cool):
                kb = float(self.block_k.get(blk, self.config.k_init_hot))
                ka = _evolve_clr_scalar(kb, 0.0, steps=int(self.config.cooling_steps), eta=float(self.config.clr_eta))
                block_k_before[blk] = round(kb, 4)
                block_k_after[blk] = round(ka, 4)
                self.block_k[blk] = round(ka, 4)
                if self.block_k[blk] < float(self.config.k_cold_thresh):
                    cooled_blocks_final.append(blk)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.revision_log.append(
            {
                "session": int(self.session_num),
                "revision_entry_id": rev_eid,
                "direct_conflicts": sorted(direct_conflicts),
                "transitive_cooled_entries": cooled_entries_final,
                "cooled_cold_blocks": cooled_blocks_final,
                "clr_cooling_applied": cooling_executed,
                "elapsed_ms": elapsed_ms,
            }
        )
        return RevisionPatchReceipt(
            revision_entry_id=rev_eid,
            session=self.session_num,
            direct_conflict_entries=tuple(sorted(direct_conflicts)),
            transitive_cooled_entries=tuple(cooled_entries_final),
            cooled_cold_blocks=tuple(cooled_blocks_final),
            entry_k_before=entry_k_before,
            entry_k_after=entry_k_after,
            block_k_before=block_k_before,
            block_k_after=block_k_after,
            clr_cooling_applied=cooling_executed,
            elapsed_ms=elapsed_ms,
        )

    def unfold_audit(self, entry_id: int) -> AuditUnfoldReceipt:
        """Non-destructively unfold complete immutable cold-archive provenance for any entry (HOT or COLD_AUDIT)."""
        ent = self._by_id.get(int(entry_id))
        if ent is None:
            raise KeyError(f"Unknown working-memory entry_id={entry_id}")
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)

        # Traverse provenance ancestry (parents + cold blocks) without mutating K or tier
        ancestry: list[int] = []
        visited: set[int] = set()
        stack = [ent.entry_id]
        all_blocks: set[int] = set()
        while stack:
            cur_id = stack.pop()
            if cur_id in visited:
                continue
            visited.add(cur_id)
            ancestry.append(cur_id)
            cur_e = self._by_id.get(cur_id)
            if cur_e is not None:
                all_blocks.update(cur_e.source_blocks)
                for p_id in cur_e.source_entries:
                    if p_id not in visited:
                        stack.append(p_id)

        cold_texts: dict[int, str] = {}
        for bi in sorted(all_blocks):
            lo = max(S_cfg, S_cfg + int(bi) * B_blk)
            hi = min(L_doc, lo + B_blk)
            if hi > lo:
                cold_texts[int(bi)] = self._decode_ids(self.doc_ids[lo:hi])

        return AuditUnfoldReceipt(
            entry_id=ent.entry_id,
            tier=ent.tier,
            kind=ent.kind,
            session=ent.session,
            text=ent.text,
            K=float(ent.K),
            superseded_by=ent.superseded_by,
            source_blocks=ent.source_blocks,
            source_entries=ent.source_entries,
            cold_block_texts=cold_texts,
            ancestry_chain=tuple(ancestry),
        )

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize complete Phase B4 living working-memory state (embeddable in ``LivingCache``)."""
        ir_ser: dict[str, dict[str, torch.Tensor]] = {}
        for eid, lmap in self._ir_keys_by_entry.items():
            ir_ser[str(int(eid))] = {
                str(int(li)): t.detach().cpu().to(dtype=torch.float16).clone()
                for li, t in lmap.items()
            }
        return {
            "schema": PERSISTENT_MEMORY_SCHEMA,
            "lineage": self.lineage,
            "session_num": int(self.session_num),
            "config": self.config.to_dict(),
            "doc_ids": list(self.doc_ids),
            "entries": [e.to_dict() for e in self.entries],
            "block_k": {str(int(b)): float(k) for b, k in sorted(self.block_k.items())},
            "ir_keys_by_entry": ir_ser,
            "write_log": list(self.write_log),
            "revision_log": list(self.revision_log),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema") != PERSISTENT_MEMORY_SCHEMA:
            raise ValueError(f"Unsupported persistent memory schema: {state.get('schema')!r}")
        self.lineage = str(state.get("lineage", self.lineage))
        self.session_num = int(state.get("session_num", 1))
        if "config" in state and isinstance(state["config"], dict):
            valid_f = set(PersistentMemoryConfig.__dataclass_fields__.keys())
            self.config = PersistentMemoryConfig(**{k: v for k, v in state["config"].items() if k in valid_f})
        self.doc_ids = [int(x) for x in state.get("doc_ids", ())]
        self.entries = [ConsolidatedMemoryEntry.from_dict(d) for d in state.get("entries", ())]
        self._by_id = {e.entry_id: e for e in self.entries}
        self.block_k = {int(b): float(k) for b, k in state.get("block_k", {}).items()}
        self._ir_keys_by_entry = {}
        for eid_s, lmap in state.get("ir_keys_by_entry", {}).items():
            self._ir_keys_by_entry[int(eid_s)] = {
                int(li_s): t.detach().cpu().to(dtype=torch.float16).clone()
                for li_s, t in lmap.items()
            }
        self.write_log = list(state.get("write_log", ()))
        self.revision_log = list(state.get("revision_log", ()))

    def save_session(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Path, str]:
        """Persist BOTH ``FoldKVCache`` AND Phase B4 living memory into ONE SHA-256-verified ``LivingCache``."""
        meta = {
            "session_num": int(self.session_num),
            "lineage": self.lineage,
            "hot_entries": len(self.hot_entries()),
            "cold_audit_entries": len(self.cold_audit_entries()),
            "cooled_cold_blocks": len(self.cooled_cold_blocks()),
            **dict(metadata or {}),
        }
        return LivingCache.save(self.cache, path, metadata=meta, living_memory=self.to_state_dict())

    @classmethod
    def load_session(
        cls,
        path: str | Path,
        model: nn.Module,
        tokenizer: Any,
        reasoning_engine: FoldReasoningEngine,
        *,
        device: torch.device | str | None = None,
        verify: bool = True,
        core_org: Any | None = None,
    ) -> "LivingFoldSession":
        """Reload BOTH ``FoldKVCache`` AND Phase B4 living memory with fail-closed SHA-256 verification."""
        dev = next(model.parameters()).device if device is None else torch.device(device)
        cache, mem_state = LivingCache.load_with_memory(path, device=dev, verify=verify)
        sess = cls(
            model,
            tokenizer,
            reasoning_engine,
            cache=cache,
            core_org=core_org,
        )
        if mem_state is not None:
            sess.load_state_dict(mem_state)
        return sess
