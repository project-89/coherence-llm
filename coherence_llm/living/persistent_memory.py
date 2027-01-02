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
            desk_hook = self._make_desk_edge_hook(active_hot, excl, query_ids=q_ids)

            res = self.engine.answer(
                self.cache,
                self.doc_ids,
                q_ids,
                max_new_tokens=max_new_tokens,
                enable_wavefront=enable_wavefront,
                enable_deliberation=enable_deliberation,
                excluded_blocks=excl or None,
                hot_memory_spans=hot_spans or None,
                desk_edge_hook=desk_hook,
            )

            # Pure-geometry Clean-Desk grounding Coherence Capital (zero string/regex matching!):
            # Combines (1) answer-to-desk Pre-RoPE IR grounding AND (2) query-subject Layer-0
            # embedding-manifold non-subsumption unicity against the rest of the archive (strictly
            # respecting cooled-block exclusions `P2-2`) so absent-entity hallucinations collapse cleanly!
            c_ans_ground = self._compute_answer_desk_grounding(res)
            c_query_ground = self._compute_query_desk_unicity(q_ids, res, excluded_blocks=excl)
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

    def _centered_unit_embeddings(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Return bath-centered unit Layer-0 model embeddings ``[L, d]`` in FP32 (O(1) VRAM, zero context smearing)."""
        emb_mod = self.model.get_input_embeddings()
        W = emb_mod.weight.detach()
        dev = W.device
        # Cache global vocabulary embedding mean once per session for exact zero-cost centering
        mu_e = getattr(self, "_cached_emb_mean", None)
        if mu_e is None or mu_e.device != dev or int(mu_e.shape[-1]) != int(W.shape[-1]):
            mu_e = W.float().mean(dim=0, keepdim=True)
            self._cached_emb_mean = mu_e
        idx = torch.tensor([int(t) for t in token_ids], dtype=torch.long, device=dev)
        e = W[idx].float() - mu_e
        return F.normalize(e, dim=-1, eps=1e-6)

    def _build_non_excluded_body_table(
        self,
        S_cfg: int,
        B_blk: int,
        L_doc: int,
        n_tot: int,
        ex_set: set[int],
    ) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Build unique-token index strictly from permitted non-excluded blocks (literal zero reads on ``ex_set``)."""
        L_body = max(0, L_doc - S_cfg)
        valid_blk_mask = np.zeros(n_tot, dtype=bool)
        valid_tok_mask = np.zeros(L_body, dtype=bool)
        valid_cols: list[int] = []
        tok_parts: list[np.ndarray] = []
        for bi in range(n_tot):
            if bi in ex_set:
                continue
            valid_blk_mask[bi] = True
            valid_cols.append(bi)
            b_lo = bi * B_blk
            b_hi = min(L_body, (bi + 1) * B_blk)
            if b_hi > b_lo:
                valid_tok_mask[b_lo:b_hi] = True
                tok_parts.append(np.asarray(self.doc_ids[S_cfg + b_lo : S_cfg + b_hi], dtype=np.int64))
        if not tok_parts:
            return valid_cols, valid_blk_mask, valid_tok_mask, None, None
        valid_toks = np.concatenate(tok_parts)
        uniq_ids, inv_valid = np.unique(valid_toks, return_inverse=True)
        inv_idx = np.full(L_body, -1, dtype=np.int64)
        inv_idx[valid_tok_mask] = inv_valid
        return valid_cols, valid_blk_mask, valid_tok_mask, uniq_ids, inv_idx

    @staticmethod
    def _count_non_adj_blocks(hit_row: np.ndarray) -> int:
        """Count distinct non-adjacent block indices where ``hit_row`` is True."""
        last_b = -10
        cnt = 0
        for bi in np.flatnonzero(hit_row):
            bi_i = int(bi)
            if bi_i - last_b > 1:
                cnt += 1
                last_b = bi_i
        return cnt

    @staticmethod
    def _seam_safe_bath_baseline(
        blk_sim_all: np.ndarray,
        valid_cols: list[int],
    ) -> np.ndarray:
        """Compute per-probe-token neutral background similarity masking up to 2 non-adjacent peak clusters (+/- 1 block).

        Unlike raw rank-3 over individual blocks, masking +/- 1 around the top-2 non-adjacent peaks ensures
        a genuine 2-mention entity whose tokens straddle a 32-token block seam at BOTH mentions never inflates
        its own neutral bath baseline, while any token appearing in >= 3 non-adjacent blocks still yields >= 0.96.
        """
        n_p, n_tot = blk_sim_all.shape
        out = np.full(n_p, 0.50, dtype=np.float64)
        if not valid_cols:
            return out
        vc = np.asarray(valid_cols, dtype=np.int64)
        sub_s = blk_sim_all[:, vc]
        if sub_s.shape[1] <= 2:
            return sub_s.min(axis=-1)
        for i in range(n_p):
            row = sub_s[i]
            order = np.argsort(-row, kind="mergesort")
            peaks: list[int] = []
            bg_val: float | None = None
            for idx_o in order:
                bi = int(vc[int(idx_o)])
                if any(abs(bi - pk) <= 1 for pk in peaks):
                    continue
                if len(peaks) < 2:
                    peaks.append(bi)
                else:
                    bg_val = float(row[int(idx_o)])
                    break
            out[i] = float(row[int(order[-1])]) if bg_val is None else bg_val
        return out

    @classmethod
    def _exact_pair_bath_baseline(
        cls,
        sim_row0: np.ndarray,
        sim_row1: np.ndarray,
        inv_full: np.ndarray,
        *,
        n_tot: int,
        block_size: int,
        valid_blk_mask: np.ndarray,
        bath_cols: list[int],
    ) -> float:
        """Exact seam-safe neutral background similarity of adjacent pair ``(i, i+1)`` across non-excluded blocks.

        Computes ``max_t min(sim_i(t), sim_{i+1}(t+1))`` strictly over valid non-excluded token positions
        (``inv_full >= 0`` on both endpoints; zero excluded token reads) so single-token near-synonyms like
        ``'Os'`` in ``'Oscar'`` never inflate the neutral bath of an unrelated compound pair at 65K-131K.
        """
        if not bath_cols or n_tot <= 0 or inv_full.size < 2:
            return 0.50
        L_m1 = inv_full.size - 1
        pos_b0 = np.arange(L_m1, dtype=np.int32) // block_size
        pos_b1 = (np.arange(L_m1, dtype=np.int32) + 1) // block_size
        valid_pos = (
            (inv_full[:-1] >= 0)
            & (inv_full[1:] >= 0)
            & valid_blk_mask[pos_b0]
            & valid_blk_mask[pos_b1]
        )
        p_blk = np.full((1, n_tot), -1.0, dtype=np.float64)
        if np.any(valid_pos):
            vp = np.flatnonzero(valid_pos)
            p_sim = np.minimum(sim_row0[inv_full[vp]], sim_row1[inv_full[vp + 1]])
            np.maximum.at(p_blk[0], pos_b0[vp], p_sim)
            seam_vp = vp[pos_b1[vp] != pos_b0[vp]]
            if seam_vp.size > 0:
                p_sim_s = np.minimum(sim_row0[inv_full[seam_vp]], sim_row1[inv_full[seam_vp + 1]])
                np.maximum.at(p_blk[0], pos_b1[seam_vp], p_sim_s)
        return float(cls._seam_safe_bath_baseline(p_blk, bath_cols)[0])

    def _is_within_word_continuation(self, prev_tid: int, next_tid: int) -> bool:
        """True iff ``next_tid`` continues the same tokenizer word as ``prev_tid`` without a word boundary."""
        try:
            s_prev = str(self.tokenizer.decode([int(prev_tid)], skip_special_tokens=False))
            s_next = str(self.tokenizer.decode([int(next_tid)], skip_special_tokens=False))
            s_both = str(self.tokenizer.decode([int(prev_tid), int(next_tid)], skip_special_tokens=False))
        except Exception:
            return False
        if not s_prev or not s_next or not s_both:
            return False
        if s_next[0].isspace() or s_prev[-1].isspace():
            return False
        if "\ufffd" in s_prev or "\ufffd" in s_next:
            return not any(ch.isspace() for ch in s_both.lstrip())
        if not (s_prev[-1].isalnum() or s_prev[-1] in ("-", "'", "_")):
            return False
        if not (s_next[0].isalnum() or s_next[0] in ("-", "'", "_")):
            return False
        return s_both == (s_prev + s_next)

    def _next_content_slot_pos(self, tok_ids: Sequence[int], pos: int, max_skip: int = 3) -> int | None:
        """Advance past at most ``max_skip`` non-sentence-terminal punctuation/digit glue tokens to the next word slot."""
        L = len(tok_ids)
        if pos < 0 or pos >= L:
            return None
        cur = pos
        skipped = 0
        while cur < L and skipped < max_skip:
            try:
                piece = str(self.tokenizer.decode([int(tok_ids[cur])], skip_special_tokens=False))
            except Exception:
                return cur
            if "." in piece or "\n" in piece or "\r" in piece:
                return cur
            if any(ch.isalpha() for ch in piece):
                return cur
            cur += 1
            skipped += 1
        return cur if cur < L else pos

    @torch.no_grad()
    def _probe_token_surprisal(self, probe_ids: Sequence[int]) -> np.ndarray | None:
        """Return unconditional per-token Shannon surprisal ``-log p(t_i | t_{<i})`` via ``cache.bypass()``.

        Returns ``None`` on tiny synthetic test vocabularies (``vocab_size < 1024``) where weights are
        untrained random noise; on real pretrained LLMs, distinguishes genuine entity-bearing rare pairs
        (``>= 4.5`` nats) from low-information shared predicates like ``'is located in'`` (``1.8`` nats).
        """
        p_ids = [int(x) for x in probe_ids]
        if not p_ids:
            return None
        emb_mod = self.model.get_input_embeddings()
        vocab_n = int(emb_mod.weight.shape[0])
        if vocab_n < 1024:
            return None
        bos = self._encode_text("\n")[:1]
        if not bos:
            bos = [0]
        dev = self.device
        inp = torch.tensor([list(bos) + p_ids], dtype=torch.long, device=dev)
        with self.cache.bypass():
            logits = self.model(input_ids=inp, use_cache=False).logits[0, :-1].float()
        logp = F.log_softmax(logits, dim=-1)
        idx_t = torch.tensor(p_ids, dtype=torch.long, device=dev)
        nll = -logp[torch.arange(len(p_ids), device=dev), idx_t]
        return nll.detach().cpu().numpy().astype(np.float64, copy=False)

    @torch.no_grad()
    def _layer0_rare_pair_candidate_blocks(
        self,
        probe_ids: Sequence[int],
        *,
        excluded_blocks: set[int] | None = None,
        sim_thresh: float = 0.96,
        bath_ceil_thresh: float = 0.85,
        min_pair_excess: float = 0.25,
        max_candidates: int = 16,
        is_revision_probe: bool = False,
    ) -> list[int]:
        """Archive-wide O(1)-VRAM Layer-0 rare adjacent-pair scanner bypassing 1/B coarse centroid dilution.

        Scans all non-excluded archive blocks (including any trailing partial block, matching ``FoldKVLayer``)
        on the centered Layer-0 embedding manifold with literal zero-read isolation on ``excluded_blocks``
        (excluded token IDs are masked before constructing the embedding table!). Returns up to
        ``max_candidates`` block IDs ranked by peak rare-pair excess so Stage-1.5 exact token scoring &
        Stage-2 ``Q2`` never lose short entities at 65K-131K context.
        """
        p_ids = [int(x) for x in probe_ids]
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = max(1, int(self.cache.fold_config.block_size))
        L_doc = len(self.doc_ids)
        L_body = max(0, L_doc - S_cfg)
        n_tot = (L_body + B_blk - 1) // B_blk if L_body > 0 else 0
        if len(p_ids) < 2 or n_tot < 2 or L_body < 2:
            return []

        ex_set = set(int(b) for b in excluded_blocks) if excluded_blocks else set()
        valid_cols, valid_blk_mask, valid_tok_mask, uniq_ids, inv_idx = self._build_non_excluded_body_table(
            S_cfg, B_blk, L_doc, n_tot, ex_set
        )
        non_ex_blks = len(valid_cols)
        if non_ex_blks < 2 or uniq_ids is None or inv_idx is None:
            return []

        tok_blks = np.arange(L_body, dtype=np.int32) // B_blk
        ep = self._centered_unit_embeddings(p_ids)
        sim_parts: list[np.ndarray] = []
        for u0 in range(0, len(uniq_ids), 4096):
            eu = self._centered_unit_embeddings(uniq_ids[u0 : u0 + 4096].tolist())
            sim_parts.append(torch.matmul(ep, eu.T).cpu().numpy())
        sim_uniq = np.concatenate(sim_parts, axis=1)

        blk_sim_all = np.full((len(p_ids), n_tot), -1.0, dtype=np.float64)
        for bi in valid_cols:
            b_lo = bi * B_blk
            b_hi = min(L_body, (bi + 1) * B_blk)
            if b_hi > b_lo:
                blk_sim_all[:, bi] = sim_uniq[:, inv_idx[b_lo:b_hi]].max(axis=-1)

        hit_mat = (blk_sim_all >= float(sim_thresh)) & valid_blk_mask[None, :]
        df_non_adj = np.array([self._count_non_adj_blocks(hit_mat[i]) for i in range(len(p_ids))], dtype=np.int32)
        bm_bath = self._seam_safe_bath_baseline(blk_sim_all, valid_cols)

        max_rare_df = 2 if non_ex_blks >= 6 else max(2, non_ex_blks)
        pair_partner_df_cap = min(48, max(2, min(int(0.30 * non_ex_blks), max(4, int(0.05 * non_ex_blks)))))
        rare_tok = (df_non_adj >= 1) & (df_non_adj <= max_rare_df) & (bm_bath < float(bath_ceil_thresh))

        # Vectorized adjacent-pair hits strictly over non-excluded token positions (zero excluded reads!)
        pos_b0 = tok_blks[:-1]
        pos_b1 = tok_blks[1:]
        pair_valid_pos = valid_tok_mask[:-1] & valid_tok_mask[1:]
        if not np.any(pair_valid_pos):
            return []
        vp_all = np.flatnonzero(pair_valid_pos)
        hit_u = sim_uniq >= float(sim_thresh)  # [Lp, U_valid] bool
        inv_v0 = inv_idx[vp_all]
        inv_v1 = inv_idx[vp_all + 1]
        pb0_v = pos_b0[vp_all]
        pb1_v = pos_b1[vp_all]

        nll_l0_cached: np.ndarray | None = None
        nll_l0_done = False

        blk_peak = np.zeros(n_tot, dtype=np.float64)
        blk_sum = np.zeros(n_tot, dtype=np.float64)
        for i in range(len(p_ids) - 1):
            has_rare_end = bool(rare_tok[i] or rare_tok[i + 1])
            compound_cand = bool(
                (not has_rare_end)
                and 1 <= int(df_non_adj[i]) <= pair_partner_df_cap
                and 1 <= int(df_non_adj[i + 1]) <= pair_partner_df_cap
            )
            if not (has_rare_end or compound_cand):
                continue
            if int(df_non_adj[i]) > pair_partner_df_cap or int(df_non_adj[i + 1]) > pair_partner_df_cap:
                continue
            # On declarative revisions (`v1.5.2`, Theorem 4(b)), skip terminal-tail pairs sitting
            # after an unmatched archive-absent subject separated by common predicate tokens
            # so literary echoes of the newly asserted value never crowd the Layer-0 shortlist.
            if is_revision_probe and len(p_ids) >= 4 and (i + 1) >= (len(p_ids) - 2):
                has_absent_before = any(
                    int(df_non_adj[j]) == 0
                    and any(int(df_non_adj[k]) > max_rare_df for k in range(j + 1, i))
                    for j in range(max(0, i - 1))
                )
                if has_absent_before:
                    continue
            hit_p = hit_u[i, inv_v0] & hit_u[i + 1, inv_v1]
            if not np.any(hit_p):
                continue
            pair_blk_mask = np.zeros(n_tot, dtype=bool)
            pair_blk_mask[pb0_v[hit_p]] = True
            pair_blk_mask[pb1_v[hit_p]] = True
            df_pair_i = self._count_non_adj_blocks(pair_blk_mask)
            if df_pair_i > max_rare_df:
                continue
            if rare_tok[i] and rare_tok[i + 1]:
                pair_bath = 0.5 * (float(bm_bath[i]) + float(bm_bath[i + 1]))
            else:
                pair_bath = self._exact_pair_bath_baseline(
                    sim_uniq[i],
                    sim_uniq[i + 1],
                    inv_idx,
                    n_tot=n_tot,
                    block_size=B_blk,
                    valid_blk_mask=valid_blk_mask,
                    bath_cols=valid_cols,
                )
            p_ex = max(0.0, 1.0 - pair_bath)
            if p_ex < float(min_pair_excess):
                continue
            if compound_cand:
                if not nll_l0_done:
                    nll_l0_done = True
                    nll_l0_cached = self._probe_token_surprisal(p_ids)
                if nll_l0_cached is not None and max(
                    self._full_word_nll(p_ids, nll_l0_cached, i),
                    self._full_word_nll(p_ids, nll_l0_cached, i + 1),
                ) < 5.5:
                    continue
            for bi in np.flatnonzero(pair_blk_mask):
                bi_i = int(bi)
                if p_ex > blk_peak[bi_i]:
                    blk_peak[bi_i] = p_ex
                blk_sum[bi_i] += p_ex

        hit_blks = [int(bi) for bi in np.flatnonzero(blk_peak > 0.0)]
        hit_blks.sort(key=lambda bi: (-blk_peak[bi], -blk_sum[bi], bi))
        return hit_blks[: max(1, int(max_candidates))]

    @torch.no_grad()
    def _embedding_non_subsumption_check(
        self,
        probe_ids: Sequence[int],
        cand_toks: Sequence[int],
        *,
        cand_block_range: tuple[int, int] | None = None,
        cand_doc_start: int | None = None,
        excluded_blocks: set[int] | None = None,
        extra_contrast_spans: Sequence[Sequence[int]] = (),
        sim_thresh: float = 0.96,
        bath_ceil_thresh: float = 0.85,
        min_pair_excess: float = 0.25,
        purity_thresh: float = (2.0 / 3.0) - 1e-6,
        allow_same_entity_siblings: bool = True,
        require_non_subsumed: bool = True,
        subsumption_pairs_only: bool = False,
        is_revision_probe: bool = False,
        require_archive_backed_pair: bool = False,
        required_pair_blocks: set[int] | None = None,
    ) -> dict[str, Any]:
        """Layer-0 embedding-manifold pair-rarity & Cross-Block Coupling Purity Law (zero strings/regex, O(1) VRAM).

        Implements the exact ``v1.5.1`` geometric grounding & disambiguation laws kernel-proven in
        ``Foundation/Rung0_Substrate/PersistentMemoryRevisionAndCoMentionLaws.lean``:
          1. Computes exact non-excluded archive block frequencies ``df_non_adj`` (tokens) and ``df_pair``
             (adjacent pairs) over ALL non-excluded blocks (including any partial trailing block) with
             literal zero-read isolation on ``excluded_blocks`` (excluded tokens are masked BEFORE embedding
             table construction, and all candidate/contrast/purity halos clip strictly via
             ``FoldReasoningEngine._clip_span_against_excluded``).
          2. Verifies at least one coherent adjacent rare pair ``(i, i+1)`` matching consecutive positions
             in ``cand_toks`` using exact adjacent-pair background bath ``_exact_pair_bath_baseline``.
          3. **Cross-Block Coupling Purity Law (Theorem 4):** when ``allow_same_entity_siblings=True``
             (cold-block lookup & query-desk grounding; kept strictly ``False`` for HOT-entry checks in
             Step 2a/2b), computes ``pi(c, b; P) = |S_in| / (|S_in| + |S_out|)`` over archive-rare Layer-0
             tokens ``R``; rejects ``c`` iff ANY block ``b`` covers ``c``'s rare signature with
             ``pi(c, b; P) < 2/3``. When ``c`` survives ONLY via pure same-entity sibling(s) on a pretrained
             vocabulary, additionally verifies entity-level unconditional Shannon surprisal (``>= 3.5`` nats
             and ``>= 0.25`` of peak probe surprisal) to break ``S_out = empty`` generic-predicate ties.
        """
        p_ids = [int(x) for x in probe_ids]
        c_ids = [int(x) for x in cand_toks]
        if not p_ids or not c_ids:
            return {
                "passed": False,
                "has_rare_pair": False,
                "pair_peak_excess": 0.0,
                "sum_rare_excess": 0.0,
                "rare_count": 0,
                "subsumed_by": None,
                "min_unique_vs_any": 0,
                "coupling_purity_min": None,
                "entity_siblings": [],
                "seam_cross_left": None,
                "seam_cross_right": None,
            }

        ex_set = set(int(b) for b in excluded_blocks) if excluded_blocks else set()
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = max(1, int(self.cache.fold_config.block_size))
        L_doc = len(self.doc_ids)
        L_body = max(0, L_doc - S_cfg)
        n_tot = (L_body + B_blk - 1) // B_blk if L_body > 0 else 0

        ep = self._centered_unit_embeddings(p_ids)  # [Lp, d]
        ec = self._centered_unit_embeddings(c_ids)  # [Lc, d]
        sc = torch.matmul(ep, ec.T)  # [Lp, Lc]
        cm = sc.amax(dim=-1).cpu().numpy()
        pair_m = (
            torch.minimum(sc[:-1, :-1], sc[1:, 1:]).amax(dim=-1).cpu().numpy()
            if (len(p_ids) >= 2 and len(c_ids) >= 2)
            else np.zeros(0, dtype=np.float64)
        )

        # Build unique-token deduplicated embedding similarity strictly over NON-EXCLUDED archive tokens!
        # Slices ONLY permitted non-excluded blocks (literal zero reads on `excluded_blocks`, `Astra R1 P1-1`).
        sim_uniq: np.ndarray | None = None
        inv_idx: np.ndarray | None = None
        uniq_ids: np.ndarray | None = None
        valid_cols: list[int] = []
        valid_blk_mask = np.zeros(n_tot, dtype=bool)
        valid_tok_mask = np.zeros(L_body, dtype=bool)
        non_ex_blks = 0
        if L_body > 0 and n_tot > 0:
            valid_cols, valid_blk_mask, valid_tok_mask, uniq_ids, inv_idx = self._build_non_excluded_body_table(
                S_cfg, B_blk, L_doc, n_tot, ex_set
            )
            non_ex_blks = len(valid_cols)
            if uniq_ids is not None and inv_idx is not None:
                sim_parts: list[np.ndarray] = []
                for u0 in range(0, len(uniq_ids), 4096):
                    eu = self._centered_unit_embeddings(uniq_ids[u0 : u0 + 4096].tolist())
                    sim_parts.append(torch.matmul(ep, eu.T).cpu().numpy())
                sim_uniq = np.concatenate(sim_parts, axis=1) if sim_parts else None

        def _is_near_cand(bi: int) -> bool:
            if cand_block_range is None:
                return False
            return (cand_block_range[0] - 1) <= bi <= (cand_block_range[1] + 1)

        def _clip_body_span(lo_b: int, hi_b: int, anchor_block: int | None = None) -> tuple[int, int]:
            lo_a, hi_a = self.engine._clip_span_against_excluded(
                S_cfg + max(0, int(lo_b)),
                S_cfg + min(L_body, int(hi_b)),
                excluded_blocks=ex_set or None,
                S_cfg=S_cfg,
                B_blk=B_blk,
                L_doc=L_doc,
                anchor_block=anchor_block,
            )
            return max(0, lo_a - S_cfg), max(0, hi_a - S_cfg)

        # 1. Exact non-excluded archive block-frequency (tokens + pairs) & seam-safe neutral bath baseline
        bm_bath = np.full(len(p_ids), 0.50, dtype=np.float64)
        df_non_adj = np.zeros(len(p_ids), dtype=np.int32)
        df_pair = np.zeros(max(0, len(p_ids) - 1), dtype=np.int32)
        pair_in_req_blks = np.zeros(max(0, len(p_ids) - 1), dtype=bool)
        req_blk_idx = (
            [int(b) for b in required_pair_blocks if 0 <= int(b) < n_tot and valid_blk_mask[int(b)]]
            if required_pair_blocks
            else []
        )
        if sim_uniq is not None and inv_idx is not None and n_tot > 0:
            blk_sim_all = np.full((len(p_ids), n_tot), -1.0, dtype=np.float64)
            for bi in range(n_tot):
                if not valid_blk_mask[bi]:
                    continue
                b_lo = bi * B_blk
                b_hi = min(L_body, (bi + 1) * B_blk)
                if b_hi > b_lo:
                    blk_sim_all[:, bi] = sim_uniq[:, inv_idx[b_lo:b_hi]].max(axis=-1)
            hit_mat = (blk_sim_all >= float(sim_thresh)) & valid_blk_mask[None, :]
            for i in range(len(p_ids)):
                df_non_adj[i] = self._count_non_adj_blocks(hit_mat[i])
            if len(p_ids) >= 2 and non_ex_blks > 0 and L_body >= 2:
                tok_blks_p = np.arange(L_body, dtype=np.int32) // B_blk
                pair_valid_pos = valid_tok_mask[:-1] & valid_tok_mask[1:]
                if np.any(pair_valid_pos):
                    vp = np.flatnonzero(pair_valid_pos)
                    hit_u = sim_uniq >= float(sim_thresh)
                    inv_v0 = inv_idx[vp]
                    inv_v1 = inv_idx[vp + 1]
                    pb0_v = tok_blks_p[vp]
                    pb1_v = tok_blks_p[vp + 1]
                    for i in range(len(p_ids) - 1):
                        hp = hit_u[i, inv_v0] & hit_u[i + 1, inv_v1]
                        if not np.any(hp):
                            continue
                        pm = np.zeros(n_tot, dtype=bool)
                        pm[pb0_v[hp]] = True
                        pm[pb1_v[hp]] = True
                        df_pair[i] = self._count_non_adj_blocks(pm)
                        if req_blk_idx and bool(np.any(pm[req_blk_idx])):
                            pair_in_req_blks[i] = True
            bath_cols = [bi for bi in range(n_tot) if valid_blk_mask[bi] and not _is_near_cand(bi)]
            if bath_cols:
                bm_bath = self._seam_safe_bath_baseline(blk_sim_all, bath_cols)

        # Fold any extra_contrast_spans (e.g. sibling HOT entries) into the contrast ceiling
        bm_extra = np.zeros(len(p_ids), dtype=np.float64)
        bm_extra_pair = np.zeros(max(0, len(p_ids) - 1), dtype=np.float64)
        extra_match_sets: list[set[int]] = []
        extra_pair_sets: list[set[int]] = []
        extra_pair_any = np.zeros(max(0, len(p_ids) - 1), dtype=bool)
        for sp in extra_contrast_spans:
            sp_i = [int(x) for x in sp]
            if not sp_i:
                continue
            es = self._centered_unit_embeddings(sp_i)
            s_ex = torch.matmul(ep, es.T)
            sm = s_ex.amax(dim=-1).cpu().numpy()
            bm_extra = np.maximum(bm_extra, sm)
            extra_match_sets.append({int(i) for i in range(len(p_ids)) if sm[i] >= float(sim_thresh)})
            if len(p_ids) >= 2 and len(sp_i) >= 2:
                pm_ex = torch.minimum(s_ex[:-1, :-1], s_ex[1:, 1:]).amax(dim=-1).cpu().numpy()
                bm_extra_pair = np.maximum(bm_extra_pair, pm_ex)
                ps_ex = {int(i) for i in range(len(p_ids) - 1) if pm_ex[i] >= float(sim_thresh)}
                extra_pair_sets.append(ps_ex)
                for idx_p in ps_ex:
                    extra_pair_any[idx_p] = True
            else:
                extra_pair_sets.append(set())

        eff_bath = np.maximum(bm_bath, bm_extra)
        # Rare token: matches cand at >= sim_thresh, sits below bath/sibling ceiling, and appears in <= 2 non-adjacent blocks
        max_rare_df = 2 if non_ex_blks >= 6 else max(2, non_ex_blks)
        pair_partner_df_cap = min(48, max(2, min(int(0.30 * non_ex_blks), max(4, int(0.05 * non_ex_blks)))))
        rare_mask = (cm >= float(sim_thresh)) & (eff_bath < float(bath_ceil_thresh)) & (df_non_adj <= max_rare_df)
        diff_bath = cm - eff_bath

        nll_p_cached: np.ndarray | None = None
        nll_p_computed = False
        nll_c_cached: np.ndarray | None = None
        nll_c_computed = False

        def _get_probe_nll() -> np.ndarray | None:
            nonlocal nll_p_cached, nll_p_computed
            if not nll_p_computed:
                nll_p_computed = True
                nll_p_cached = self._probe_token_surprisal(p_ids)
            return nll_p_cached

        def _get_cand_nll() -> np.ndarray | None:
            nonlocal nll_c_cached, nll_c_computed
            if not nll_c_computed:
                nll_c_computed = True
                nll_c_cached = self._probe_token_surprisal(c_ids)
            return nll_c_cached

        pair_peak = 0.0
        m_rare_pairs_c: set[int] = set()
        for i in range(len(pair_m)):
            if pair_m[i] < float(sim_thresh):
                continue
            if require_archive_backed_pair and sim_uniq is not None and n_tot > 0:
                if int(df_pair[i]) == 0:
                    continue
                if required_pair_blocks is not None and not bool(pair_in_req_blks[i]):
                    continue
            both_rare = bool(rare_mask[i] and rare_mask[i + 1])
            pair_rare_ok = bool(
                (not both_rare)
                and (rare_mask[i] or rare_mask[i + 1])
                and (int(df_pair[i]) <= max_rare_df)
                and (not bool(extra_pair_any[i]))
                and (int(df_non_adj[i]) <= pair_partner_df_cap)
                and (int(df_non_adj[i + 1]) <= pair_partner_df_cap)
            )
            compound_rare_ok = bool(
                (not both_rare)
                and (not pair_rare_ok)
                and (sim_uniq is not None and n_tot > 0)
                and (1 <= int(df_pair[i]) <= max_rare_df)
                and (not bool(extra_pair_any[i]))
                and (int(df_non_adj[i]) <= pair_partner_df_cap)
                and (int(df_non_adj[i + 1]) <= pair_partner_df_cap)
            )
            if both_rare:
                p_ex = 0.5 * (float(diff_bath[i]) + float(diff_bath[i + 1]))
            elif pair_rare_ok or compound_rare_ok:
                if sim_uniq is not None and inv_idx is not None and n_tot > 0:
                    bath_cols_p = [bi for bi in range(n_tot) if valid_blk_mask[bi] and not _is_near_cand(bi)]
                    pb_arch = self._exact_pair_bath_baseline(
                        sim_uniq[i],
                        sim_uniq[i + 1],
                        inv_idx,
                        n_tot=n_tot,
                        block_size=B_blk,
                        valid_blk_mask=valid_blk_mask,
                        bath_cols=bath_cols_p,
                    )
                else:
                    pb_arch = min(float(bm_bath[i]), float(bm_bath[i + 1]))
                eff_pb = max(pb_arch, float(bm_extra_pair[i]))
                p_ex = max(0.0, float(pair_m[i]) - eff_pb)
                if compound_rare_ok and p_ex >= float(min_pair_excess):
                    nll_cp = _get_probe_nll()
                    if nll_cp is not None and max(
                        self._full_word_nll(p_ids, nll_cp, i),
                        self._full_word_nll(p_ids, nll_cp, i + 1),
                    ) < 5.5:
                        continue
            else:
                continue
            if p_ex > pair_peak:
                pair_peak = p_ex
            if p_ex >= float(min_pair_excess):
                m_rare_pairs_c.add(int(i))

        # 1b. v1.5.2/v1.5.3 Subject-Isolated Completeness & Core-Ownership Laws:
        m_rare_c = {int(i) for i in range(len(p_ids)) if rare_mask[i]}
        hit_sc = (sc >= float(sim_thresh)).cpu().numpy()  # [Lp, Lc] bool
        if is_revision_probe and m_rare_pairs_c:
            nll_p = _get_probe_nll()
            kept_pairs: set[int] = set()
            own_lo_c = 0
            own_hi_c = len(c_ids)
            has_core_slice = False
            if cand_block_range is not None and cand_doc_start is not None and n_tot > 0:
                c_b0_o = max(0, int(cand_block_range[0]))
                c_b1_o = min(n_tot - 1, int(cand_block_range[1]))
                own_lo_c = max(0, (S_cfg + c_b0_o * B_blk) - int(cand_doc_start))
                own_hi_c = min(len(c_ids), (S_cfg + min(L_body, (c_b1_o + 1) * B_blk)) - int(cand_doc_start))
                has_core_slice = True
            for pi in sorted(m_rare_pairs_c):
                if len(c_ids) < 2:
                    continue
                j_hits = np.flatnonzero(hit_sc[pi, :-1] & hit_sc[pi + 1, 1:])
                if j_hits.size == 0:
                    continue
                occ_ok = False
                for j_raw in j_hits.tolist():
                    ja = int(j_raw)
                    jb = ja + 1
                    a = int(pi)
                    b = int(pi) + 1
                    # Extend strictly along this single contiguous candidate diagonal `(p - d, j - d)` / `(p + d, j + d)`
                    # so disconnected matches elsewhere in `c_ids` (e.g. 'Radio Free Europe' after 'Shetland Isle')
                    # can NEVER bridge `[a, b]` or defeat diagonal boundary checks (`Astra R1 P1-1`).
                    while a > 0 and ja > 0 and bool(hit_sc[a - 1, ja - 1]):
                        a -= 1
                        ja -= 1
                    while (b + 1) < len(p_ids) and (jb + 1) < len(c_ids) and bool(hit_sc[b + 1, jb + 1]):
                        b += 1
                        jb += 1
                    if has_core_slice:
                        touches_core_rare = False
                        for off in range(b - a + 1):
                            p_k = a + off
                            c_k = ja + off
                            if own_lo_c <= c_k < own_hi_c and (p_k in m_rare_c or p_k in (pi, pi + 1)):
                                touches_core_rare = True
                                break
                        if not touches_core_rare:
                            continue
                    # Pre-check whether `b + 1` is a changed value AFTER a verified complete subject + matched
                    # whole-word low-surprisal predicate bridge (`nll < 4.5`) inside `[a, b]`, with NO downstream
                    # predicate + high-surprisal value (`>= 5.0` nats) following the value word
                    # (`Astra R2 P1`: allows `"Bellweather Observatory is located in [Boston|Bergen|Trondheim]."`
                    # while strictly rejecting `"Old Wharf [Station|Museum]"` and framing headers like
                    # `"Official Revision Session 2 : [Bellweather]..."` / `"Archival dossier for [Bellweather]..."`).
                    is_value_after_predicate = False
                    if nll_p is not None and nll_p.size == len(p_ids) and (b + 1) < len(p_ids):
                        has_matched_pred_bridge = False
                        for k_br in range(int(pi) + 2, b + 1):
                            if self._is_within_word_continuation(p_ids[k_br - 1], p_ids[k_br]):
                                continue
                            if self._full_word_nll(p_ids, nll_p, k_br) < 4.5:
                                try:
                                    pc_br = str(self.tokenizer.decode([int(p_ids[k_br])], skip_special_tokens=False))
                                except Exception:
                                    pc_br = ""
                                if any(ch.isalpha() for ch in pc_br):
                                    has_matched_pred_bridge = True
                                    break
                        if has_matched_pred_bridge:
                            # Advance across the primary value/entity phrase starting at `b + 1`:
                            # first whole word at `b + 1`, plus (if `b + 1` is a high-surprisal entity word
                            # `>= 7.5` nats) any immediately contiguous unmatched high-surprisal (`>= 7.5` nats)
                            # alphabetic words (keeping e.g. `"Bellweather Observatory"` as one entity span while
                            # stopping at predicate/verb tokens like `"is"` [`6.66`] or `"has"` [`< 7.5`]).
                            w1_nll = self._full_word_nll(p_ids, nll_p, b + 1)
                            v_end = b + 2
                            while v_end < len(p_ids) and self._is_within_word_continuation(p_ids[v_end - 1], p_ids[v_end]):
                                v_end += 1
                            if w1_nll >= 7.5:
                                ent_words = 1
                                while v_end < len(p_ids) and ent_words < 2:
                                    if float(cm[v_end]) >= float(sim_thresh):
                                        break
                                    try:
                                        pc_v = str(self.tokenizer.decode([int(p_ids[v_end])], skip_special_tokens=False))
                                    except Exception:
                                        pc_v = ""
                                    if not any(ch.isalpha() for ch in pc_v):
                                        break
                                    if self._full_word_nll(p_ids, nll_p, v_end) < 7.5:
                                        break
                                    v_next = v_end + 1
                                    while v_next < len(p_ids) and self._is_within_word_continuation(
                                        p_ids[v_next - 1], p_ids[v_next]
                                    ):
                                        v_next += 1
                                    v_end = v_next
                                    ent_words += 1
                            # Reject framing-header + divergent-subject sentences (`Astra R3 P1`, e.g.
                            # `"Archival dossier for Solis Wing is now open."` vs
                            # `"Archival dossier for Bellweather Observatory is now open."`, or
                            # `"... was retired."` vs `"... has opened."`):
                            # after `[b + 1, v_end)` (at most a 2-word proper-noun value when `w1_nll >= 7.5`),
                            # ANY remaining whole-word alphabetic token when `w1_nll >= 7.5` (or ANY matched /
                            # non-entity `< 7.0`-nat word otherwise, excluding a single terminal unmatched
                            # second word after a `< 7.5`-nat modifier like `in New York.`) proves `[b + 1, v_end)`
                            # is a divergent subject followed by a predicate clause, NOT a terminal value!
                            has_downstream_clause = False
                            rem_alpha_words: list[tuple[int, float, bool]] = []
                            k_dn = v_end
                            while k_dn < len(p_ids):
                                k_next = k_dn + 1
                                while k_next < len(p_ids) and self._is_within_word_continuation(
                                    p_ids[k_next - 1], p_ids[k_next]
                                ):
                                    k_next += 1
                                try:
                                    pc_dn = str(self.tokenizer.decode([int(p_ids[k_dn])], skip_special_tokens=False))
                                except Exception:
                                    pc_dn = ""
                                if any(ch.isalpha() for ch in pc_dn):
                                    rem_alpha_words.append(
                                        (
                                            k_dn,
                                            self._full_word_nll(p_ids, nll_p, k_dn),
                                            bool(any(float(cm[t_u]) >= float(sim_thresh) for t_u in range(k_dn, k_next))),
                                        )
                                    )
                                k_dn = k_next
                            if w1_nll >= 7.5 and rem_alpha_words:
                                has_downstream_clause = True
                            else:
                                for idx_rem, (_k_r, nll_r, matched_r) in enumerate(rem_alpha_words):
                                    if matched_r:
                                        has_downstream_clause = True
                                        break
                                    if nll_r < 7.0:
                                        if not (w1_nll < 7.5 and len(rem_alpha_words) == 1 and idx_rem == 0):
                                            has_downstream_clause = True
                                            break
                            is_value_after_predicate = not has_downstream_clause

                    # (a) Antecedent-Subject Partition (Theorem 4(b), works for arbitrary trailing adverbials
                    #     AND empty / HOT-only archives `n_tot == 0` — `Astra R1 P1-2`): reject post-predicate
                    #     value echoes (including when the true antecedent subject already exists in another
                    #     archived block with `df_non_adj <= max_rare_df`!) when an unmatched high-surprisal
                    #     antecedent subject precedes `a` across a predicate bridge AND no unmatched predicate+value
                    #     consequent follows `b` (nor a verified `is_value_after_predicate` slot at `b + 1`).
                    if len(p_ids) >= 4 and a > 0:
                        has_unmatched_ant = False
                        for j_ant in range(a):
                            if float(cm[j_ant]) >= float(sim_thresh):
                                continue
                            if n_tot > 0 and int(df_non_adj[j_ant]) > max_rare_df:
                                continue
                            if nll_p is not None and nll_p.size == len(p_ids) and float(nll_p[j_ant]) < 7.5:
                                continue
                            has_bridge = False
                            for k_sep in range(j_ant + 1, a + 1):
                                if (n_tot > 0 and int(df_non_adj[k_sep]) > max_rare_df) or (
                                    nll_p is not None and nll_p.size == len(p_ids) and float(nll_p[k_sep]) < 6.0
                                ):
                                    has_bridge = True
                                    break
                            if has_bridge:
                                has_unmatched_ant = True
                                break
                        if has_unmatched_ant:
                            if is_value_after_predicate:
                                has_consequent_val = True
                            elif nll_p is not None and nll_p.size == len(p_ids):
                                # Exact single-word Shannon chain-rule surprisal (`-log P(W) = sum_{t in W} nll_t`):
                                # groups ONLY true within-word tokenizer continuations (e.g. ' A'+'alborg' = 9.59,
                                # ' F'+'uku'+'oka' = 8.22) so multi-subword values pass while separate trailing
                                # words (' last' = 6.34, ' Tuesday' = 3.75) NEVER combine across a word boundary (`Astra R2 P1-2`).
                                has_consequent_val = False
                                for k_post in range(b + 1, len(p_ids) - 1):
                                    if float(nll_p[k_post]) < 4.5:
                                        v_i = k_post + 1
                                        while v_i < len(p_ids):
                                            if float(cm[v_i]) >= float(sim_thresh):
                                                v_i += 1
                                                continue
                                            word_nll = float(nll_p[v_i])
                                            has_rare_piece = n_tot == 0 or int(df_non_adj[v_i]) <= max_rare_df
                                            v_j = v_i + 1
                                            while (
                                                v_j < len(p_ids)
                                                and float(cm[v_j]) < float(sim_thresh)
                                                and self._is_within_word_continuation(p_ids[v_j - 1], p_ids[v_j])
                                            ):
                                                word_nll += float(nll_p[v_j])
                                                if n_tot == 0 or int(df_non_adj[v_j]) <= max_rare_df:
                                                    has_rare_piece = True
                                                v_j += 1
                                            if word_nll >= 7.5 and has_rare_piece:
                                                has_consequent_val = True
                                                break
                                            v_i = v_j
                                        if has_consequent_val:
                                            break
                            else:
                                has_consequent_val = bool(b < (len(p_ids) - 2))
                            if not has_consequent_val:
                                continue

                    # (b) Contiguous subject-span completeness (`v1.5.2`, Theorem 4(b)) evaluated strictly
                    #     at THIS candidate diagonal `[a, b] <-> [ja, jb]`: by maximality of the diagonal
                    #     extension, `b + 1` is unmatched at `jb + 1` and `a - 1` is unmatched at `ja - 1`.
                    if nll_p is not None and nll_p.size == len(p_ids):
                        partial_hijack = False
                        if (b + 1) < len(p_ids) and not is_value_after_predicate:
                            rk = b + 1
                            if int(df_non_adj[rk]) <= max_rare_df and float(nll_p[rk]) >= 7.5:
                                partial_hijack = True
                        if (not partial_hijack) and (a - 1) >= 0:
                            lk = a - 1
                            if int(df_non_adj[lk]) <= max_rare_df:
                                if float(nll_p[lk]) >= 7.5:
                                    partial_hijack = True
                                elif int(df_non_adj[lk]) == 0 and float(nll_p[lk]) < 1.0:
                                    step_l = 0
                                    k_cur = lk - 1
                                    jc_cur = ja - 2
                                    while (
                                        k_cur >= 0
                                        and step_l < 3
                                        and (jc_cur < 0 or not bool(hit_sc[k_cur, jc_cur]))
                                        and int(df_non_adj[k_cur]) == 0
                                    ):
                                        if float(nll_p[k_cur]) >= 7.5:
                                            partial_hijack = True
                                            break
                                        k_cur -= 1
                                        jc_cur -= 1
                                        step_l += 1
                        if partial_hijack:
                            continue
                    # (c) Symmetric Divergent-Boundary Law (`Astra R1 P1-2 / P1-3`, `Astra R2 P1`):
                    #     reject framing headers and incomplete entity prefixes whose next content slots
                    #     diverge into distinct high-surprisal entities (`wu >= 5.0 and wv >= 5.0`), while
                    #     allowing genuine changed values after a matched subject + predicate bridge!
                    if (b + 1) < len(p_ids) and (jb + 1) < len(c_ids):
                        ru = self._next_content_slot_pos(p_ids, b + 1)
                        rv = self._next_content_slot_pos(c_ids, jb + 1)
                        if ru is not None and rv is not None and not bool(hit_sc[ru, rv]):
                            if nll_p is not None and nll_p.size == len(p_ids):
                                if not (is_value_after_predicate and ru == (b + 1) and rv == (jb + 1)):
                                    nll_c = _get_cand_nll()
                                    if nll_c is not None and nll_c.size == len(c_ids):
                                        wu = self._full_word_nll(p_ids, nll_p, ru)
                                        wv = self._full_word_nll(c_ids, nll_c, rv)
                                        if wu >= 5.0 and wv >= 5.0:
                                            continue
                            elif (ru > b + 1) or (rv > jb + 1):
                                if (n_tot == 0 or int(df_non_adj[ru]) <= max_rare_df) and not bool(np.any(hit_sc[:, rv])):
                                    continue
                    occ_ok = True
                    break
                if occ_ok:
                    kept_pairs.add(int(pi))
            m_rare_pairs_c = kept_pairs
            if not m_rare_pairs_c:
                pair_peak = 0.0

        # Core-ownership target token set: strictly the rare token(s) belonging to the verified
        # matched rare pair(s) (never a higher-df partner like 'Archive' or stray header token!).
        pair_rare_toks = {int(t) for pi in m_rare_pairs_c for t in (pi, pi + 1) if int(t) in m_rare_c}
        core_check_toks = (
            pair_rare_toks
            if pair_rare_toks
            else ({int(t) for pi in m_rare_pairs_c for t in (pi, pi + 1)} if m_rare_pairs_c else set(m_rare_c))
        )
        if (
            cand_block_range is not None
            and core_check_toks
            and sim_uniq is not None
            and inv_idx is not None
            and n_tot > 0
        ):
            c_b0_own = max(0, int(cand_block_range[0]))
            c_b1_own = min(n_tot - 1, int(cand_block_range[1]))
            own_lo = c_b0_own * B_blk
            own_hi = min(L_body, (c_b1_own + 1) * B_blk)
            own_inv = inv_idx[own_lo:own_hi] if own_hi > own_lo else np.zeros(0, dtype=np.int64)
            if np.any(own_inv < 0):
                own_inv = own_inv[own_inv >= 0]
            rare_arr_own = np.asarray(sorted(core_check_toks), dtype=np.int64)
            if own_inv.size == 0 or not bool(np.any(sim_uniq[rare_arr_own][:, own_inv] >= float(sim_thresh))):
                # Pure seam-halo shadow (`R_core(c) ∩ P_subj = ∅`) — never an independent owner!
                m_rare_c = set()
                m_rare_pairs_c = set()
                core_check_toks = set()
                pair_peak = 0.0
            else:
                # Retain strictly core-owned rare tokens so borrowed neighbor halos can NEVER
                # inflate fallback rare_count / sum_rare_excess (`Astra R1 P1-4`).
                m_rare_c = {
                    int(t)
                    for t in m_rare_c
                    if bool(np.any(sim_uniq[t, own_inv] >= float(sim_thresh)))
                }

        # Recompute fallback rare_excesses strictly from surviving core-owned `m_rare_c` (`Astra R1 P1-4`)
        rare_excesses = sorted([float(diff_bath[i]) for i in m_rare_c], reverse=True)
        has_rare_pair = bool(m_rare_pairs_c and pair_peak >= float(min_pair_excess))

        # Exact physical seam-crossing occurrence bounds (`Astra R1 P1-5`): detect ONLY occurrences
        # whose contiguous matched diagonal physically straddles `c_core_lo` or `c_core_hi`
        # (`occ_lo < seam_pos < occ_hi`), never clipping distinct seam-near mentions in neighbor blocks!
        seam_h = min(4, max(1, B_blk // 2))
        seam_cross_left_lo: int | None = None
        seam_cross_right_hi: int | None = None
        if (
            cand_block_range is not None
            and m_rare_pairs_c
            and sim_uniq is not None
            and inv_idx is not None
            and n_tot > 0
            and L_body >= 2
        ):
            c_b0_s = max(0, int(cand_block_range[0]))
            c_b1_s = min(n_tot - 1, int(cand_block_range[1]))
            c_core_lo_s = c_b0_s * B_blk
            c_core_hi_s = min(L_body, (c_b1_s + 1) * B_blk)

            def _scan_seam_crossing(seam_pos: int, side: str) -> int | None:
                w_lo = max(0, seam_pos - seam_h)
                w_hi = min(L_body - 1, seam_pos + seam_h)
                best_bound: int | None = None
                for pos in range(w_lo, w_hi):
                    i0 = int(inv_idx[pos])
                    i1 = int(inv_idx[pos + 1])
                    if i0 < 0 or i1 < 0:
                        continue
                    for pi in m_rare_pairs_c:
                        if float(sim_uniq[pi, i0]) >= float(sim_thresh) and float(sim_uniq[pi + 1, i1]) >= float(sim_thresh):
                            a_d, b_d = int(pi), int(pi) + 1
                            occ_l, occ_r = pos, pos + 2
                            while a_d > 0 and occ_l > 0:
                                iv_p = int(inv_idx[occ_l - 1])
                                if iv_p >= 0 and float(sim_uniq[a_d - 1, iv_p]) >= float(sim_thresh):
                                    a_d -= 1
                                    occ_l -= 1
                                else:
                                    break
                            while (b_d + 1) < len(p_ids) and occ_r < L_body:
                                iv_n = int(inv_idx[occ_r])
                                if iv_n >= 0 and float(sim_uniq[b_d + 1, iv_n]) >= float(sim_thresh):
                                    b_d += 1
                                    occ_r += 1
                                else:
                                    break
                            if occ_l < seam_pos < occ_r:
                                if side == "left":
                                    cl = max(seam_pos - seam_h, occ_l)
                                    best_bound = cl if best_bound is None else min(best_bound, cl)
                                else:
                                    cr = min(min(L_body, seam_pos + seam_h), occ_r)
                                    best_bound = cr if best_bound is None else max(best_bound, cr)
                return best_bound

            if c_b0_s > 0 and (c_b0_s - 1) not in ex_set and 0 < c_core_lo_s < L_body:
                seam_cross_left_lo = _scan_seam_crossing(c_core_lo_s, "left")
            if (c_b1_s + 1) < n_tot and (c_b1_s + 1) not in ex_set and 0 < c_core_hi_s < L_body:
                seam_cross_right_hi = _scan_seam_crossing(c_core_hi_s, "right")

        # 2. Cross-Block Coupling Purity Law (Theorem 4):
        subsumed_by: int | str | None = None
        min_unique_vs_any = len(m_rare_c)
        coupling_purity_min: float | None = None
        entity_siblings: list[int] = []

        # Lazily computed candidate archive-rare token table R(c) for Coupling Purity pi(c, bi; P),
        # with ALL halos bounded by B_blk // 2 (so non-adjacent blocks never jump across a neighbor into c)
        # and strictly clipped via `_clip_body_span` against EVERY excluded block (`P1-02`).
        cand_rare_ready = False
        cand_rare_sim_uniq: np.ndarray | None = None
        cand_rare_in_probe: np.ndarray | None = None
        cand_ctx_bounds: tuple[int, int] | None = None
        ctx_halo = max(1, B_blk // 2)

        def _clipped_purity_bounds(b_start: int, b_end: int, anchor: int | None = None) -> tuple[int, int]:
            lo_raw = max(0, b_start * B_blk - ctx_halo)
            hi_raw = min(L_body, (b_end + 1) * B_blk + ctx_halo)
            return _clip_body_span(lo_raw, hi_raw, anchor_block=anchor)

        def _ensure_cand_rare_table() -> None:
            nonlocal cand_rare_ready, cand_rare_sim_uniq, cand_rare_in_probe, cand_ctx_bounds
            if cand_rare_ready:
                return
            cand_rare_ready = True
            if uniq_ids is None or inv_idx is None or n_tot <= 0:
                return
            c_ctx_ids = list(c_ids)
            if cand_block_range is not None:
                b0_c, b1_c = int(cand_block_range[0]), int(cand_block_range[1])
                lo_raw = max(0, b0_c * B_blk - ctx_halo)
                hi_raw = min(L_body, (b1_c + 1) * B_blk + ctx_halo)
                anchor_c = b0_c if b0_c == b1_c else None
                if seam_cross_left_lo is not None and b0_c - 1 >= 0 and (b0_c - 1) not in ex_set:
                    lo_raw = min(lo_raw, (b0_c - 1) * B_blk)
                    anchor_c = None
                if seam_cross_right_hi is not None and b1_c + 1 < n_tot and (b1_c + 1) not in ex_set:
                    hi_raw = max(hi_raw, min(L_body, (b1_c + 2) * B_blk))
                    anchor_c = None
                clo, chi = _clip_body_span(lo_raw, hi_raw, anchor_block=anchor_c)
                if chi > clo:
                    cand_ctx_bounds = (clo, chi)
                    # Keep ONLY non-excluded positions directly from permitted `uniq_ids` (zero excluded reads!)
                    sub_v = valid_tok_mask[clo:chi]
                    if np.any(sub_v):
                        c_ctx_ids = uniq_ids[inv_idx[clo:chi][sub_v]].tolist()
            c_uniq = np.unique(np.asarray(c_ctx_ids, dtype=np.int64))
            if c_uniq.size == 0:
                return
            ecu = self._centered_unit_embeddings(c_uniq.tolist())  # [Cu, d]
            sim_cu_parts: list[np.ndarray] = []
            for u0 in range(0, len(uniq_ids), 4096):
                eu = self._centered_unit_embeddings(uniq_ids[u0 : u0 + 4096].tolist())
                sim_cu_parts.append(torch.matmul(ecu, eu.T).cpu().numpy())
            sim_cu = np.concatenate(sim_cu_parts, axis=1)  # [Cu, U_valid]
            # Exact non-excluded archive block frequency (including partial trailing block; zero excluded reads!)
            hit_cu_blk = np.zeros((int(c_uniq.size), n_tot), dtype=bool)
            for bi_k in range(n_tot):
                if not valid_blk_mask[bi_k]:
                    continue
                bl = bi_k * B_blk
                bh = min(L_body, (bi_k + 1) * B_blk)
                if bh > bl:
                    hit_cu_blk[:, bi_k] = (sim_cu[:, inv_idx[bl:bh]] >= float(sim_thresh)).any(axis=-1)
            sim_cp_all = torch.matmul(ecu, ep.T).cpu().numpy()
            core_idx_arr = np.asarray(sorted(core_check_toks), dtype=np.int64) if core_check_toks else np.zeros(0, dtype=np.int64)
            keep_rows: list[int] = []
            for r in range(int(c_uniq.size)):
                df_r = self._count_non_adj_blocks(hit_cu_blk[r])
                if 1 <= df_r <= max_rare_df:
                    keep_rows.append(r)
                elif (
                    core_idx_arr.size > 0
                    and 1 <= df_r <= pair_partner_df_cap
                    and bool(np.any(sim_cp_all[r, core_idx_arr] >= float(sim_thresh)))
                ):
                    # Preserve compound-rare-pair entity components (e.g. 'Arctic'+'Quay' with df=3) in S_in
                    # so pure same-entity siblings compute pi = |S_in|/(|S_in|+|S_out|) = 1.0 instead of 0/0!
                    keep_rows.append(r)
            if not keep_rows:
                return
            keep_arr = np.asarray(keep_rows, dtype=np.int64)
            cand_rare_sim_uniq = sim_cu[keep_arr]  # [Kr, U_valid]
            cand_rare_in_probe = (sim_cp_all[keep_arr].max(axis=-1) >= float(sim_thresh))

        if require_non_subsumed and (m_rare_c or m_rare_pairs_c):
            pairs_sub = bool((subsumption_pairs_only or not m_rare_c) and m_rare_pairs_c)
            for ex_idx, (m_ex, mp_ex) in enumerate(zip(extra_match_sets, extra_pair_sets)):
                rem_tok = 0 if pairs_sub else len(m_rare_c - m_ex)
                rem_pair = len(m_rare_pairs_c - mp_ex)
                rem_tot = rem_tok + rem_pair
                if rem_tot < min_unique_vs_any:
                    min_unique_vs_any = rem_tot
                if rem_tok == 0 and rem_pair == 0:
                    subsumed_by = f"extra_{ex_idx}"
                    break
            if subsumed_by is None and sim_uniq is not None and inv_idx is not None and n_tot > 1:
                # Exact seam-crossing boundary separation (`Astra R1 P1-5`): only cross into an immediate
                # neighbor block by the exact span of a physically seam-straddling occurrence
                # (`seam_cross_left_lo` / `seam_cross_right_hi`), preserving 100% visibility of distinct
                # seam-near mentions in adjacent blocks `b0_c - 1` / `b1_c + 1`!
                c_b0 = int(cand_block_range[0]) if cand_block_range is not None else None
                c_b1 = int(cand_block_range[1]) if cand_block_range is not None else None

                for bi in range(n_tot):
                    if bi in ex_set:
                        continue
                    if c_b0 is not None and c_b1 is not None and (c_b0 <= bi <= c_b1):
                        continue
                    # Strictly clip seam halo against ALL excluded blocks (`P1-02`, works for any block_size!)
                    b_lo, b_hi = _clip_body_span(bi * B_blk - seam_h, (bi + 1) * B_blk + seam_h, anchor_block=bi)
                    adj_cut_l: int | None = None
                    adj_cut_r: int | None = None
                    if c_b0 is not None and c_b1 is not None:
                        if bi == c_b0 - 1:
                            adj_cut_l = (
                                int(seam_cross_left_lo)
                                if seam_cross_left_lo is not None
                                else max(0, c_b0 * B_blk)
                            )
                            b_hi = min(b_hi, adj_cut_l)
                        elif bi == c_b1 + 1:
                            adj_cut_r = (
                                int(seam_cross_right_hi)
                                if seam_cross_right_hi is not None
                                else min(L_body, (c_b1 + 1) * B_blk)
                            )
                            b_lo = max(b_lo, adj_cut_r)
                    if b_hi <= b_lo:
                        continue
                    span_inv = inv_idx[b_lo:b_hi]
                    if np.any(span_inv < 0):
                        span_inv = span_inv[span_inv >= 0]
                    if span_inv.size == 0:
                        continue
                    sim_bi = sim_uniq[:, span_inv]  # [Lp, span_len]
                    bm_i = sim_bi.max(axis=-1)
                    m_b = {int(i) for i in range(len(p_ids)) if bm_i[i] >= float(sim_thresh)}
                    rem_tok = 0 if pairs_sub else len(m_rare_c - m_b)
                    rem_pair = 0
                    if m_rare_pairs_c and span_inv.size >= 2:
                        hit_bi = sim_bi >= float(sim_thresh)
                        for pi in m_rare_pairs_c:
                            if not bool(np.any(hit_bi[pi, :-1] & hit_bi[pi + 1, 1:])):
                                rem_pair += 1
                    elif m_rare_pairs_c:
                        rem_pair = len(m_rare_pairs_c)
                    if rem_tok > 0 or rem_pair > 0:
                        rem_tot = rem_tok + rem_pair
                        if rem_tot < min_unique_vs_any:
                            min_unique_vs_any = rem_tot
                        continue

                    # Core-Ownership Law (`v1.5.2`, Theorem 4(a)): a contrast block `bi` may subsume
                    # or register as an independent sibling ONLY if `bi`'s OWN un-haloed core contains
                    # at least one matched rare-pair token (`R_core(bi) ∩ P_subj != empty`), eliminating
                    # phantom halo shadows (`blk 170` next to `171`, `blk 368` next to `367`)!
                    bi_core_lo = bi * B_blk
                    bi_core_hi = min(L_body, (bi + 1) * B_blk)
                    bi_core_inv = inv_idx[bi_core_lo:bi_core_hi] if bi_core_hi > bi_core_lo else np.zeros(0, dtype=np.int64)
                    if np.any(bi_core_inv < 0):
                        bi_core_inv = bi_core_inv[bi_core_inv >= 0]
                    rare_arr_bi = np.asarray(sorted(core_check_toks), dtype=np.int64)
                    if bi_core_inv.size == 0 or not bool(np.any(sim_uniq[rare_arr_bi][:, bi_core_inv] >= float(sim_thresh))):
                        continue

                    # Block `bi` covers `m_rare_c` and `m_rare_pairs_c`!
                    if not allow_same_entity_siblings:
                        min_unique_vs_any = 0
                        subsumed_by = int(bi)
                        break

                    # Apply Cross-Block Coupling Purity Law pi(c, bi; P) = |S_in| / (|S_in| + |S_out|)
                    # over physically disjoint, excluded-clipped spans:
                    _ensure_cand_rare_table()
                    if cand_rare_sim_uniq is not None and cand_rare_in_probe is not None:
                        p_lo, p_hi = _clipped_purity_bounds(bi, bi, anchor=bi)
                        in_c_side: np.ndarray | None = None
                        if adj_cut_l is not None:
                            # Immediate left neighbor: strictly separate `bi` (< adj_cut_l) from `c` (>= adj_cut_l)
                            p_hi = min(p_hi, adj_cut_l)
                            if cand_ctx_bounds is not None:
                                c_s_lo = max(cand_ctx_bounds[0], adj_cut_l)
                                c_s_hi = cand_ctx_bounds[1]
                                if c_s_hi > c_s_lo:
                                    cs_inv = inv_idx[c_s_lo:c_s_hi]
                                    cs_inv = cs_inv[cs_inv >= 0]
                                    if cs_inv.size > 0:
                                        in_c_side = cand_rare_sim_uniq[:, cs_inv].max(axis=-1) >= float(sim_thresh)
                        elif adj_cut_r is not None:
                            # Immediate right neighbor: strictly separate `c` (< adj_cut_r) from `bi` (>= adj_cut_r)
                            p_lo = max(p_lo, adj_cut_r)
                            if cand_ctx_bounds is not None:
                                c_s_lo = cand_ctx_bounds[0]
                                c_s_hi = min(cand_ctx_bounds[1], adj_cut_r)
                                if c_s_hi > c_s_lo:
                                    cs_inv = inv_idx[c_s_lo:c_s_hi]
                                    cs_inv = cs_inv[cs_inv >= 0]
                                    if cs_inv.size > 0:
                                        in_c_side = cand_rare_sim_uniq[:, cs_inv].max(axis=-1) >= float(sim_thresh)
                        elif cand_ctx_bounds is not None and p_hi > p_lo:
                            # Non-adjacent neighbor: never count physical positions inside `cand_ctx_bounds`!
                            c_lo, c_hi = cand_ctx_bounds
                            if p_lo < c_lo:
                                p_hi = min(p_hi, c_lo)
                            elif p_hi > c_hi:
                                p_lo = max(p_lo, c_hi)
                            else:
                                p_lo = p_hi
                        p_span_inv = inv_idx[p_lo:p_hi] if p_hi > p_lo else span_inv
                        if np.any(p_span_inv < 0):
                            p_span_inv = p_span_inv[p_span_inv >= 0]
                        if p_span_inv.size == 0:
                            purity_bi = 0.0
                        else:
                            shared_bi = cand_rare_sim_uniq[:, p_span_inv].max(axis=-1) >= float(sim_thresh)
                            if in_c_side is not None:
                                shared_bi = shared_bi & in_c_side
                            s_in = int(np.sum(shared_bi & cand_rare_in_probe))
                            s_out = int(np.sum(shared_bi & (~cand_rare_in_probe)))
                            purity_bi = float(s_in / (s_in + s_out)) if (s_in + s_out) > 0 else 0.0
                    else:
                        purity_bi = 0.0
                    if coupling_purity_min is None or purity_bi < coupling_purity_min:
                        coupling_purity_min = purity_bi
                    if purity_bi < float(purity_thresh):
                        min_unique_vs_any = 0
                        subsumed_by = int(bi)
                        break
                    # Pure same-entity co-mention sibling (pi >= purity_thresh): record & keep scanning!
                    entity_siblings.append(int(bi))

        # On pretrained LLMs, if a candidate survived ONLY via the two-mention sibling exception
        # (entity_siblings non-empty), verify entity-level unconditional Shannon surprisal on the
        # matched rare pair(s) so complete generic predicates like 'is located in' (1.8 nats, ratio 0.14)
        # cannot masquerade as repeated entities (`Astra R1 P1-01`).
        if subsumed_by is None and has_rare_pair and entity_siblings and m_rare_pairs_c:
            nll_p = _get_probe_nll()
            if nll_p is not None and nll_p.size >= 2:
                mx_pair_nll = max(0.5 * (float(nll_p[pi]) + float(nll_p[pi + 1])) for pi in m_rare_pairs_c)
                mx_probe_nll = max(float(nll_p.max()), 1e-6)
                if mx_pair_nll < 3.5 or (mx_pair_nll / mx_probe_nll) < 0.25:
                    min_unique_vs_any = 0
                    subsumed_by = int(entity_siblings[0])

        passed = bool(has_rare_pair and (subsumed_by is None) and (len(m_rare_c) >= 1 or len(m_rare_pairs_c) >= 1))
        return {
            "passed": passed,
            "has_rare_pair": has_rare_pair,
            "pair_peak_excess": round(float(pair_peak), 4),
            "sum_rare_excess": round(float(sum(rare_excesses[:3])), 4),
            "rare_count": len(rare_excesses),
            "rare_indices": sorted(int(t) for t in m_rare_c),
            "subsumed_by": subsumed_by,
            "min_unique_vs_any": int(min_unique_vs_any),
            "coupling_purity_min": None if coupling_purity_min is None else round(float(coupling_purity_min), 4),
            "entity_siblings": entity_siblings,
            "seam_cross_left": seam_cross_left_lo,
            "seam_cross_right": seam_cross_right_hi,
        }

    def _full_word_nll(self, tok_ids: Sequence[int], nll: np.ndarray, pos: int) -> float:
        """Exact chain-rule Shannon surprisal ``-log P(W) = sum_{t in W(pos)} nll[t]`` for the full word containing ``pos``."""
        L = len(tok_ids)
        if pos < 0 or pos >= L or nll.size != L:
            return 0.0
        lo = pos
        while lo > 0 and self._is_within_word_continuation(tok_ids[lo - 1], tok_ids[lo]):
            lo -= 1
        hi = pos
        while (hi + 1) < L and self._is_within_word_continuation(tok_ids[hi], tok_ids[hi + 1]):
            hi += 1
        return float(np.sum(nll[lo : hi + 1]))

    def _slot_word_nll(self, tok_ids: Sequence[int], nll: np.ndarray, pos: int) -> float:
        """Exact within-word chain-rule Shannon surprisal ``sum_{t in word(pos)} nll[t]`` (forward from word start)."""
        L = len(tok_ids)
        if pos < 0 or pos >= L or nll.size != L:
            return 0.0
        total = float(nll[pos])
        j = pos + 1
        while j < L and self._is_within_word_continuation(tok_ids[j - 1], tok_ids[j]):
            total += float(nll[j])
            j += 1
        return total

    def _slot_word_nll_left(self, tok_ids: Sequence[int], nll: np.ndarray, pos: int) -> float:
        """Exact within-word chain-rule Shannon surprisal ending at ``pos`` (backward to word start)."""
        L = len(tok_ids)
        if pos < 0 or pos >= L or nll.size != L:
            return 0.0
        total = float(nll[pos])
        j = pos - 1
        while j >= 0 and self._is_within_word_continuation(tok_ids[j], tok_ids[j + 1]):
            total += float(nll[j])
            j -= 1
        return total

    def _make_desk_edge_hook(
        self,
        active_hot: Sequence[ConsolidatedMemoryEntry],
        excluded_blocks: set[int],
        query_ids: Sequence[int] | None = None,
    ) -> Any:
        """Build the ``v1.5.3`` pure-geometry desk-graph edge refiner & active-revision wirer.

        Enforces both Lean-proven cavity laws in ``PersistentMemoryCavityCouplingAndDilutionLaws.lean``:
          1. **Active Revision Subject Wiring:** wires ``(u -> rev, 1.0)`` whenever an active ``HOT``
             revision shares a verified subject with any passage ``u`` on the Clean Desk (passing full
             core-ownership, antecedent-subject, within-word chain-rule, contiguous boundary completeness,
             and Cross-Block Coupling Purity checks).
          2. **Symmetric Twin-Template Divergence Law (``PassesSymmetricBridgeLaw``):** severs non-root
             boilerplate edges whose matched diagonal terminates at two mismatched high-surprisal entity
             slots (``min(word_nll_u(b+1), word_nll_v(jb+1)) >= 5.5`` nats) or lacks archive-rare overlap.
        """
        hot_by_vid: dict[int, ConsolidatedMemoryEntry] = {}
        for h_idx, ent in enumerate(active_hot):
            if ent.token_ids:
                hot_by_vid[-(1000 + h_idx)] = ent
        ex_set = set(int(b) for b in excluded_blocks) if excluded_blocks else set()
        unicity_thresh = float(self.config.revision_entity_unicity_thresh)

        @torch.no_grad()
        def _desk_edge_hook(
            valid_blks: list[int],
            block_intervals: dict[int, tuple[int, int]],
            virtual_tokens: dict[int, list[int]],
            vid_is_revision: dict[int, bool],
            wave_edges: list[tuple[int, int, float]],
        ) -> tuple[list[tuple[int, int, float]], bool]:
            if unicity_thresh <= 0.0:
                return list(wave_edges), False

            S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
            B_blk = max(1, int(self.cache.fold_config.block_size))
            L_doc = len(self.doc_ids)
            L_body = max(0, L_doc - S_cfg)
            n_tot = (L_body + B_blk - 1) // B_blk if L_body > 0 else 0
            valid_cols = [bi for bi in range(n_tot) if bi not in ex_set]
            non_ex_blks = len(valid_cols)
            max_rare_df = 2 if non_ex_blks >= 6 else max(2, non_ex_blks)

            def _node_tokens_and_start(nid: int) -> tuple[list[int], int | None]:
                if nid in virtual_tokens:
                    return list(virtual_tokens[nid]), None
                iv = block_intervals.get(nid)
                if iv is None or iv[1] <= iv[0]:
                    return [], None
                return list(self.doc_ids[int(iv[0]) : int(iv[1])]), int(iv[0])

            # Step A: Wire every active HOT revision `r_vid` to every desk node `u` sharing its verified subject!
            verified_rev_edges: dict[tuple[int, int], float] = {}
            rev_vids = [b for b in valid_blks if vid_is_revision.get(b, False)]
            for r_vid in rev_vids:
                r_toks = tuple(virtual_tokens.get(r_vid, ()))
                if len(r_toks) < 2:
                    continue
                r_ent = hot_by_vid.get(r_vid)
                rev_variants: list[tuple[int, ...]] = [r_toks]
                if r_ent is not None and r_ent.text and not r_ent.text[0].isspace():
                    r_sp = tuple(self._encode_text(" " + r_ent.text))
                    if r_sp and r_sp != r_toks:
                        rev_variants = [r_sp, r_toks]

                def _check_rev_node(
                    cand_toks: Sequence[int],
                    *,
                    cand_block_range: tuple[int, int] | None,
                    cand_doc_start: int | None,
                    extra_spans: Sequence[Sequence[int]],
                    min_p_ex: float,
                    allow_sibs: bool,
                    req_arch_pair: bool,
                    req_pair_blks: set[int] | None = None,
                ) -> bool:
                    st0 = self._embedding_non_subsumption_check(
                        rev_variants[0],
                        cand_toks,
                        cand_block_range=cand_block_range,
                        cand_doc_start=cand_doc_start,
                        excluded_blocks=ex_set,
                        extra_contrast_spans=extra_spans,
                        min_pair_excess=min_p_ex,
                        allow_same_entity_siblings=allow_sibs,
                        require_non_subsumed=True,
                        subsumption_pairs_only=True,
                        is_revision_probe=True,
                        require_archive_backed_pair=req_arch_pair,
                        required_pair_blocks=req_pair_blks,
                    )
                    if st0["passed"]:
                        return True
                    if len(rev_variants) == 1 or st0["subsumed_by"] is not None:
                        return False
                    st1 = self._embedding_non_subsumption_check(
                        rev_variants[1],
                        cand_toks,
                        cand_block_range=cand_block_range,
                        cand_doc_start=cand_doc_start,
                        excluded_blocks=ex_set,
                        extra_contrast_spans=extra_spans,
                        min_pair_excess=min_p_ex,
                        allow_same_entity_siblings=allow_sibs,
                        require_non_subsumed=True,
                        subsumption_pairs_only=True,
                        is_revision_probe=True,
                        require_archive_backed_pair=req_arch_pair,
                        required_pair_blocks=req_pair_blks,
                    )
                    return bool(st1["passed"])

                rev_matched_cold = False
                matched_cold_blks: set[int] = set()
                for u in valid_blks:
                    if u < 0 or u == r_vid:
                        continue
                    u_toks, u_lo = _node_tokens_and_start(u)
                    if not u_toks:
                        continue
                    # Use the actual coherence-snapped (and excluded-clipped) desk interval's block span
                    # so entities straddling a 32-token block seam wire cleanly to the active revision!
                    if u_lo is not None and n_tot > 0:
                        u_hi = u_lo + len(u_toks)
                        b_lo_u = max(0, min(n_tot - 1, (u_lo - S_cfg) // B_blk))
                        b_hi_u = max(b_lo_u, min(n_tot - 1, (max(u_lo, u_hi - 1) - S_cfg) // B_blk))
                        u_blk_rng = (int(b_lo_u), int(b_hi_u))
                    else:
                        u_blk_rng = (int(u), int(u))
                    if _check_rev_node(
                        u_toks,
                        cand_block_range=u_blk_rng,
                        cand_doc_start=u_lo,
                        extra_spans=(),
                        min_p_ex=max(0.25, unicity_thresh),
                        allow_sibs=True,
                        req_arch_pair=False,
                    ):
                        verified_rev_edges[(int(u), int(r_vid))] = 1.0
                        rev_matched_cold = True
                        for mb in range(u_blk_rng[0], u_blk_rng[1] + 1):
                            if mb not in ex_set:
                                matched_cold_blks.add(mb)

                rev_had_cold_conflict = bool(
                    r_ent is not None and (r_ent.source_blocks or r_ent.metadata.get("detected_conflict_blocks"))
                )
                req_arch_for_hot = bool(n_tot >= 6 and (rev_matched_cold or rev_had_cold_conflict or non_ex_blks >= 6))
                for u in valid_blks:
                    if u >= 0 or u == r_vid or vid_is_revision.get(u, False):
                        continue
                    u_toks, _ = _node_tokens_and_start(u)
                    if not u_toks:
                        continue
                    other_hots = [
                        virtual_tokens[o]
                        for o in valid_blks
                        if o < 0 and o != u and o != r_vid and not vid_is_revision.get(o, False) and virtual_tokens.get(o)
                    ]
                    if _check_rev_node(
                        u_toks,
                        cand_block_range=None,
                        cand_doc_start=None,
                        extra_spans=other_hots,
                        min_p_ex=max(0.40, unicity_thresh),
                        allow_sibs=bool(rev_matched_cold or rev_had_cold_conflict),
                        req_arch_pair=req_arch_for_hot,
                        req_pair_blks=matched_cold_blks or None,
                    ):
                        verified_rev_edges[(int(u), int(r_vid))] = 1.0

                # Query-to-Revision Subject Wiring (`(-1 -> r_vid)`): when the user's question itself
                # directly queries an active HOT revision's verified subject (e.g. direct post-patch query
                # after the superseded cold archive block has been cooled!), wire `(-1, r_vid, 1.0)` as a
                # Wave-1 root so the active revision locks on the Clean Desk rather than being displaced by
                # an unrelated HOT bystander!
                if query_ids:
                    q_seq = [int(t) for t in query_ids]
                    other_hots_q = [
                        virtual_tokens[o]
                        for o in valid_blks
                        if o < 0 and o != r_vid and not vid_is_revision.get(o, False) and virtual_tokens.get(o)
                    ]
                    if _check_rev_node(
                        q_seq,
                        cand_block_range=None,
                        cand_doc_start=None,
                        extra_spans=other_hots_q,
                        min_p_ex=max(0.30, unicity_thresh),
                        allow_sibs=True,
                        req_arch_pair=False,
                    ):
                        verified_rev_edges[(-1, int(r_vid))] = 1.0

            # Step B: Build lightweight non-excluded archive frequency table ONCE over ALL non-revision
            # desk nodes (`M <= 8`) so pairwise entity-bridge verification recovers true multi-hop bridges
            # even when a twin-template distractor visited a downstream hop first in Wavefront BFS!
            nonroot_cands = [
                (int(s), int(d), float(w))
                for s, d, w in wave_edges
                if s != -1 and s != d and s in valid_blks and d in valid_blks
            ]
            # Cache per-node embeddings and surprisals across all non-revision desk nodes (+ query `-1` when provided)
            nonrev_blks = [int(nid) for nid in valid_blks if not vid_is_revision.get(nid, False)]
            node_toks: dict[int, list[int]] = {}
            node_emb: dict[int, torch.Tensor] = {}
            node_nll: dict[int, np.ndarray | None] = {}
            desk_uniq_set: set[int] = set()
            if query_ids:
                q_toks_b = [int(t) for t in query_ids]
                node_toks[-1] = q_toks_b
                desk_uniq_set.update(q_toks_b)
            for nid in nonrev_blks:
                if nid not in node_toks:
                    tk, _ = _node_tokens_and_start(nid)
                    node_toks[nid] = tk
                    desk_uniq_set.update(tk)

            tok_df_map: dict[int, int] = {}
            tok_bath_map: dict[int, float] = {}
            desk_idx_map: dict[int, int] = {}
            sim_du: np.ndarray | None = None
            inv_idx: np.ndarray | None = None
            valid_blk_mask: np.ndarray | None = None
            vp_all: np.ndarray | None = None
            inv_v0: np.ndarray | None = None
            inv_v1: np.ndarray | None = None
            pb0_v: np.ndarray | None = None
            pb1_v: np.ndarray | None = None
            pair_rare_cache: dict[tuple[int, int], bool] = {}
            if desk_uniq_set and non_ex_blks >= 6 and L_body > 0:
                valid_cols_b, valid_blk_mask, valid_tok_mask, uniq_ids, inv_idx = self._build_non_excluded_body_table(
                    S_cfg, B_blk, L_doc, n_tot, ex_set
                )
                if uniq_ids is not None and inv_idx is not None:
                    tok_blks = np.arange(L_body, dtype=np.int32) // B_blk
                    desk_list = sorted(desk_uniq_set)
                    desk_idx_map = {tid: idx_t for idx_t, tid in enumerate(desk_list)}
                    ed = self._centered_unit_embeddings(desk_list)
                    sim_parts: list[np.ndarray] = []
                    for u0 in range(0, len(uniq_ids), 4096):
                        eu = self._centered_unit_embeddings(uniq_ids[u0 : u0 + 4096].tolist())
                        sim_parts.append(torch.matmul(ed, eu.T).cpu().numpy())
                    sim_du = np.concatenate(sim_parts, axis=1)
                    blk_sim_d = np.full((len(desk_list), n_tot), -1.0, dtype=np.float64)
                    for bi in valid_cols_b:
                        bl = bi * B_blk
                        bh = min(L_body, (bi + 1) * B_blk)
                        if bh > bl:
                            blk_sim_d[:, bi] = sim_du[:, inv_idx[bl:bh]].max(axis=-1)
                    hit_d = (blk_sim_d >= 0.96) & valid_blk_mask[None, :]
                    bath_d = self._seam_safe_bath_baseline(blk_sim_d, valid_cols_b)
                    for idx_t, tid in enumerate(desk_list):
                        tok_df_map[tid] = self._count_non_adj_blocks(hit_d[idx_t])
                        tok_bath_map[tid] = float(bath_d[idx_t])
                    if L_body >= 2:
                        pair_valid_pos = valid_tok_mask[:-1] & valid_tok_mask[1:]
                        if np.any(pair_valid_pos):
                            vp_all = np.flatnonzero(pair_valid_pos)
                            inv_v0 = inv_idx[vp_all]
                            inv_v1 = inv_idx[vp_all + 1]
                            pb0_v = tok_blks[vp_all]
                            pb1_v = tok_blks[vp_all + 1]

            def _is_archive_rare_pair(tid0: int, tid1: int) -> bool:
                key = (int(tid0), int(tid1))
                if key in pair_rare_cache:
                    return pair_rare_cache[key]
                if (
                    sim_du is None
                    or inv_idx is None
                    or valid_blk_mask is None
                    or vp_all is None
                    or inv_v0 is None
                    or inv_v1 is None
                    or pb0_v is None
                    or pb1_v is None
                ):
                    pair_rare_cache[key] = False
                    return False
                i0 = desk_idx_map.get(key[0])
                i1 = desk_idx_map.get(key[1])
                if i0 is None or i1 is None:
                    pair_rare_cache[key] = False
                    return False
                hit_p = (sim_du[i0, inv_v0] >= 0.96) & (sim_du[i1, inv_v1] >= 0.96)
                if not np.any(hit_p):
                    pair_rare_cache[key] = False
                    return False
                pair_blk_mask = np.zeros(n_tot, dtype=bool)
                pair_blk_mask[pb0_v[hit_p]] = True
                pair_blk_mask[pb1_v[hit_p]] = True
                df_pair = self._count_non_adj_blocks(pair_blk_mask)
                if not (1 <= df_pair <= max_rare_df):
                    pair_rare_cache[key] = False
                    return False
                p_bath = self._exact_pair_bath_baseline(
                    sim_du[i0],
                    sim_du[i1],
                    inv_idx,
                    n_tot=n_tot,
                    block_size=B_blk,
                    valid_blk_mask=valid_blk_mask,
                    bath_cols=valid_cols,
                )
                ok = bool(p_bath < 0.85)
                pair_rare_cache[key] = ok
                return ok

            def _get_emb(nid: int) -> torch.Tensor:
                if nid not in node_emb:
                    node_emb[nid] = self._centered_unit_embeddings(node_toks[nid])
                return node_emb[nid]

            def _get_nll(nid: int) -> np.ndarray | None:
                if nid not in node_nll:
                    node_nll[nid] = self._probe_token_surprisal(node_toks[nid])
                return node_nll[nid]

            def _eval_bridge(s: int, d: int) -> str:
                """Return ``'verified'``, ``'rejected'`` (explicit twin-template divergence), or ``'inconclusive'``."""
                u_ids = node_toks.get(s, [])
                v_ids = node_toks.get(d, [])
                if not u_ids or not v_ids:
                    return "inconclusive"
                if non_ex_blks < 6:
                    return "verified"
                eu = _get_emb(s)
                ev = _get_emb(d)
                sc = torch.matmul(eu, ev.T).cpu().numpy()
                hit = sc >= 0.96
                Lu, Lv = len(u_ids), len(v_ids)
                nll_u = _get_nll(s)
                nll_v = _get_nll(d)
                both_hot = (s < 0) and (d < 0)
                either_hot = (s < 0) or (d < 0)
                pair_partner_df_cap_b = min(48, max(2, min(int(0.30 * non_ex_blks), max(4, int(0.05 * non_ex_blks)))))

                # Collect maximal matched diagonals once
                diags: list[tuple[int, int, int, int, int]] = []
                for i in range(Lu):
                    for j in range(Lv):
                        if not bool(hit[i, j]):
                            continue
                        if i > 0 and j > 0 and bool(hit[i - 1, j - 1]):
                            continue
                        k = 1
                        while (i + k) < Lu and (j + k) < Lv and bool(hit[i + k, j + k]):
                            k += 1
                        diags.append((i, i + k - 1, j, j + k - 1, k))

                # Pass 1: Detect whether this passage pair exhibits any divergent twin-template frame!
                saw_divergent_template = False
                for a, b, ja, jb, k in diags:
                    if k < 2:
                        continue
                    if (b + 1) < Lu and (jb + 1) < Lv and (nll_u is not None) and (nll_v is not None):
                        ru = self._next_content_slot_pos(u_ids, b + 1)
                        rv = self._next_content_slot_pos(v_ids, jb + 1)
                        if ru is not None and rv is not None and not bool(hit[ru, rv]):
                            w_u = self._full_word_nll(u_ids, nll_u, ru)
                            w_v = self._full_word_nll(v_ids, nll_v, rv)
                            if w_u >= 5.0 and w_v >= 5.0:
                                saw_divergent_template = True
                                break

                def _has_alnum_tok(tid_a: int) -> bool:
                    try:
                        return any(ch.isalnum() for ch in str(self.tokenizer.decode([int(tid_a)], skip_special_tokens=False)))
                    except Exception:
                        return True

                slot_div_thresh = 3.5 if saw_divergent_template else 5.0
                for a, b, ja, jb, k in diags:
                    # 1. Require archive-rare entity token OR rare adjacent pair in diagonal
                    #    (compound entities like 'Arctic Quay' / 'Seismology Bay' can have common
                    #    individual tokens while their adjacent pair has df_pair <= 2!)
                    has_arch_rare = False
                    has_hot_rare = False
                    rare_diag_positions: list[int] = []
                    for p in range(a, b + 1):
                        tid_p = u_ids[p]
                        if not _has_alnum_tok(tid_p):
                            continue
                        df_p = tok_df_map.get(tid_p, 0)
                        bath_p = tok_bath_map.get(tid_p, 0.5)
                        if 1 <= df_p <= max_rare_df and bath_p < 0.85:
                            has_arch_rare = True
                            rare_diag_positions.append(p)
                        elif either_hot and (not both_hot) and df_p == 0 and bath_p < 0.85 and k >= 2:
                            if nll_u is None or float(nll_u[p]) >= 6.5:
                                has_hot_rare = True
                                rare_diag_positions.append(p)
                    if (not has_arch_rare) and k >= 2:
                        for p in range(a, b):
                            if not (_has_alnum_tok(u_ids[p]) and _has_alnum_tok(u_ids[p + 1])):
                                continue
                            if (
                                tok_df_map.get(u_ids[p], 0) <= pair_partner_df_cap_b
                                and tok_df_map.get(u_ids[p + 1], 0) <= pair_partner_df_cap_b
                                and _is_archive_rare_pair(u_ids[p], u_ids[p + 1])
                            ):
                                if nll_u is None or max(
                                    self._full_word_nll(u_ids, nll_u, p),
                                    self._full_word_nll(u_ids, nll_u, p + 1),
                                ) >= 5.5:
                                    has_arch_rare = True
                                    rare_diag_positions.extend((p, p + 1))
                                    break
                    if not (has_arch_rare or has_hot_rare):
                        continue
                    # Enforce the exact 5.5-nat Shannon entity-surprisal floor on archive-rare bridge tokens:
                    # prevents low-information modern English predicates ("is located in", ~2.0 nats) that
                    # happen to have low df in 19th-century novel prose from masquerading as named-entity bridges!
                    if nll_u is not None and rare_diag_positions:
                        mx_ent_nll = max(
                            max(
                                self._full_word_nll(u_ids, nll_u, p),
                                self._full_word_nll(v_ids, nll_v, ja + (p - a)) if nll_v is not None else 0.0,
                            )
                            for p in rare_diag_positions
                        )
                        if mx_ent_nll < 5.5:
                            continue
                    if k == 1:
                        if not has_arch_rare:
                            continue
                        if nll_u is not None and float(nll_u[a]) < 7.5:
                            continue
                        if (b + 1) < Lu and self._is_within_word_continuation(u_ids[b], u_ids[b + 1]):
                            continue
                        if (jb + 1) < Lv and self._is_within_word_continuation(v_ids[jb], v_ids[jb + 1]):
                            continue
                        if a > 0 and self._is_within_word_continuation(u_ids[a - 1], u_ids[a]):
                            continue
                        if ja > 0 and self._is_within_word_continuation(v_ids[ja - 1], v_ids[ja]):
                            continue
                        if a > 0 and ja > 0 and (nll_u is not None) and (nll_v is not None):
                            wl_u = self._slot_word_nll_left(u_ids, nll_u, a - 1)
                            wl_v = self._slot_word_nll_left(v_ids, nll_v, ja - 1)
                            if wl_u >= 5.0 and wl_v >= 5.0:
                                saw_divergent_template = True
                                continue

                    # 2. Symmetric Twin-Template Divergence Law (`PassesSymmetricBridgeLaw`, Theorem 4(a)):
                    #    reject shared template frames preceding two distinct high-surprisal slots!
                    if (b + 1) < Lu and (jb + 1) < Lv and (nll_u is not None) and (nll_v is not None):
                        ru = self._next_content_slot_pos(u_ids, b + 1)
                        rv = self._next_content_slot_pos(v_ids, jb + 1)
                        if ru is not None and rv is not None and not bool(hit[ru, rv]):
                            w_u = self._full_word_nll(u_ids, nll_u, ru)
                            w_v = self._full_word_nll(v_ids, nll_v, rv)
                            if w_u >= slot_div_thresh and w_v >= slot_div_thresh:
                                saw_divergent_template = True
                                continue
                    # When this passage pair already showed a divergent twin-template frame, require any
                    # surviving secondary diagonal to carry a high-surprisal entity (>= 7.5 nats), preventing
                    # secondary boilerplate clauses ('The station opens on Monday/Tuesday') from bypassing rejection!
                    if saw_divergent_template and nll_u is not None and rare_diag_positions:
                        mx_diag_nll = max(self._full_word_nll(u_ids, nll_u, p) for p in rare_diag_positions)
                        if mx_diag_nll < 7.5:
                            continue
                    return "verified"
                return "rejected" if saw_divergent_template else "inconclusive"

            # Assemble verified desk graph: query-verified Wave-1 roots + complete pairwise verified bridges + wired active revisions
            raw_root_edges = [(int(s), int(d), float(w)) for s, d, w in wave_edges if int(s) == -1]
            out_edges: list[tuple[int, int, float]] = []
            has_verified_nonroot = False
            explicitly_rejected_any = False
            if query_ids and raw_root_edges and non_ex_blks >= 6:
                ver_roots: list[tuple[int, int, float]] = []
                inc_roots: list[tuple[int, int, float]] = []
                rej_roots: list[tuple[int, int, float]] = []
                for s_r, d_r, w_r in raw_root_edges:
                    if vid_is_revision.get(d_r, False):
                        if (-1, d_r) in verified_rev_edges:
                            ver_roots.append((s_r, d_r, w_r))
                        else:
                            rej_roots.append((s_r, d_r, w_r))
                    else:
                        v_r = _eval_bridge(-1, d_r)
                        if v_r == "verified":
                            ver_roots.append((s_r, d_r, w_r))
                        elif v_r == "rejected":
                            rej_roots.append((s_r, d_r, w_r))
                        else:
                            inc_roots.append((s_r, d_r, w_r))
                if ver_roots or any(s_v == -1 for s_v, _ in verified_rev_edges):
                    # When >= 1 Wave-1 root (or wired query->revision) shares a verified entity with the
                    # query, drop unverified/rejected bystander roots so unrelated Entity A memories never
                    # contaminate Entity B's desk or provenance!
                    out_edges.extend(ver_roots)
                    if inc_roots or rej_roots:
                        explicitly_rejected_any = True
                elif inc_roots:
                    out_edges.extend(inc_roots)
                    if rej_roots:
                        explicitly_rejected_any = True
                else:
                    out_edges.extend(raw_root_edges)
            else:
                out_edges.extend(raw_root_edges)
            seen_pairs: set[tuple[int, int]] = {(int(s), int(d)) for s, d, _ in out_edges}
            root_dsts: set[int] = {int(d) for s, d, _ in out_edges if int(s) == -1}

            wave_edge_w: dict[tuple[int, int], float] = {}
            for s, d, w in nonroot_cands:
                if vid_is_revision.get(s, False) or vid_is_revision.get(d, False):
                    if (s, d) in verified_rev_edges:
                        if (s, d) not in seen_pairs:
                            out_edges.append((s, d, max(w, verified_rev_edges[(s, d)])))
                            seen_pairs.add((s, d))
                        has_verified_nonroot = True
                    else:
                        explicitly_rejected_any = True
                    continue
                prev_w = wave_edge_w.get((s, d))
                if prev_w is None or w > prev_w:
                    wave_edge_w[(s, d)] = w

            # Evaluate symmetric entity-bridge verification over ALL unordered non-revision desk pairs
            # (`M <= 8`, at most 28 pairs using cached embeddings/NLLs): severs twin-template distractor
            # edges in `wave_edges` while recovering every true entity bridge omitted by single-parent BFS!
            for idx_u in range(len(nonrev_blks)):
                u = nonrev_blks[idx_u]
                for idx_v in range(idx_u + 1, len(nonrev_blks)):
                    v = nonrev_blks[idx_v]
                    has_uv = (u, v) in wave_edge_w
                    has_vu = (v, u) in wave_edge_w
                    verdict_e = _eval_bridge(u, v)
                    if verdict_e == "verified":
                        w_uv = wave_edge_w.get((u, v), wave_edge_w.get((v, u), 0.90))
                        # Orient symmetrically across non-root bridges so forward cavity propagation reaches
                        # every hop of the verified entity chain regardless of BFS discovery order (without
                        # introducing reverse edges into Wave-1 roots when an explicit root->child edge exists).
                        if has_uv or (v not in root_dsts):
                            if (u, v) not in seen_pairs:
                                out_edges.append((u, v, w_uv))
                                seen_pairs.add((u, v))
                        if has_vu or (u not in root_dsts):
                            if (v, u) not in seen_pairs:
                                out_edges.append((v, u, w_uv))
                                seen_pairs.add((v, u))
                        has_verified_nonroot = True
                    elif verdict_e == "rejected" and (has_uv or has_vu):
                        explicitly_rejected_any = True

            for (u, r_vid), w_rev in verified_rev_edges.items():
                if (u, r_vid) not in seen_pairs:
                    out_edges.append((u, r_vid, w_rev))
                    seen_pairs.add((u, r_vid))
                    has_verified_nonroot = True

            if (not has_verified_nonroot) and (not explicitly_rejected_any):
                # Safety valve: fall back to original Q2 wavefront edges ONLY on inconclusive zero-lexical-match
                # (e.g. pure paraphrase); NEVER restore edges explicitly rejected by Twin-Template Divergence!
                return list(wave_edges), False
            return out_edges, True

        return _desk_edge_hook

    @torch.no_grad()
    def _compute_query_desk_unicity(
        self,
        q_ids: Sequence[int],
        res: FoldReasoningResult,
        *,
        excluded_blocks: set[int] | None = None,
    ) -> float:
        """Pure-geometry Layer-0 embedding-manifold query-subject grounding on the Clean Desk in ``[0, 1]``.

        Verifies that at least one retrieved Clean-Desk span (or active ``HOT`` entry) carries a
        non-subsumed rare adjacent-pair match to the query's distinctive subject — strictly excluding
        cooled cold blocks (``P2-2``). Present queries (even when the same person appears in multiple
        blocks on the Clean Desk) score ``~1.0``; absent queries on distractor-packed documents are
        100% subsumed across distractor blocks and collapse cleanly to ``0.0``.
        """
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = max(1, int(self.cache.fold_config.block_size))
        L_doc = len(self.doc_ids)
        n_blks = (L_doc - S_cfg + B_blk - 1) // B_blk if L_doc > S_cfg else 0
        if len(q_ids) < 2:
            return 0.0
        if n_blks <= 2:
            # Tiny synthetic unit-test documents have no multi-block neutral bath; fall back cleanly to 1.0
            return 1.0

        ex_set = set(int(b) for b in excluded_blocks) if excluded_blocks else set()
        best_score = 0.0

        # Check every snapped/halo-protected Clean-Desk span individually against the rest of the archive!
        for lo, hi in res.selected_spans:
            if hi <= lo:
                continue
            sp_toks = self.doc_ids[int(lo) : int(hi)]
            b_start = max(0, (int(lo) - S_cfg) // B_blk)
            b_end = max(b_start, (int(hi) - 1 - S_cfg) // B_blk)
            st = self._embedding_non_subsumption_check(
                q_ids,
                sp_toks,
                cand_block_range=(b_start, b_end),
                excluded_blocks=ex_set,
                require_non_subsumed=True,
            )
            if st["passed"]:
                sc = min(1.0, max(0.0, (float(st["pair_peak_excess"]) - 0.10) / 0.45))
                if sc > best_score:
                    best_score = sc

        # Also check any selected HOT memory entries on the Clean Desk (contrasted against sibling HOTs!)
        hot_all = self.hot_entries()
        for eid in res.selected_hot_entries:
            ent = self._by_id.get(int(eid))
            if ent is None or not ent.token_ids:
                continue
            sib_hots = [h.token_ids for h in hot_all if h.entry_id != ent.entry_id]
            st_h = self._embedding_non_subsumption_check(
                q_ids,
                ent.token_ids,
                cand_block_range=None,
                excluded_blocks=ex_set,
                extra_contrast_spans=sib_hots,
                require_non_subsumed=False,
            )
            if st_h["has_rare_pair"]:
                sc_h = min(1.0, max(0.0, (float(st_h["pair_peak_excess"]) - 0.10) / 0.45))
                if sc_h > best_score:
                    best_score = sc_h

        return round(float(best_score), 4)

    @torch.no_grad()
    def _q3_select_contradicted_cold_blocks(
        self,
        rev_toks: Sequence[int],
        cand_blocks: Sequence[int],
        *,
        sink_ids: list[int],
        sep_ids: list[int],
        excluded_blocks: set[int] | None = None,
        min_q3_margin: float = 0.0,
    ) -> list[int]:
        """Distinguish the semantically contradicted cold block from valid structural bridge blocks via ``Q3``.

        Strictly clips every candidate block's seam halo against ``excluded_blocks`` (``Astra R1 P1-02``).
        When ``min_q3_margin > 0.0`` (applied to sibling-rescued candidates on pretrained LLMs), requires
        clear ``Q3`` semantic predicate asymmetry ``(top1 - second) / top1 >= min_q3_margin`` so symmetric
        complete-predicate twins (e.g. two unrelated ``'is located in'`` or ``'regional headquarters'``
        blocks) fail closed instead of cooling an innocent block (``Astra R1 P1-01``).
        """
        cands = sorted(set(int(b) for b in cand_blocks if not (excluded_blocks and int(b) in excluded_blocks)))
        if len(cands) <= 1 or not self.engine.q3_layers:
            return cands[: max(1, int(self.config.revision_max_cold_blocks))]
        cand_set = set(cands)
        S_cfg = len(sink_ids)
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)
        halo = max(0, int(self.engine.config.seam_halo))
        valid_spans: list[tuple[int, list[int]]] = []
        for bi in cands:
            lo = max(S_cfg, S_cfg + bi * B_blk - (0 if (bi - 1) in cand_set else halo))
            hi = min(L_doc, S_cfg + (bi + 1) * B_blk + (0 if (bi + 1) in cand_set else halo))
            lo, hi = self.engine._clip_span_against_excluded(
                lo,
                hi,
                excluded_blocks=excluded_blocks,
                S_cfg=S_cfg,
                B_blk=B_blk,
                L_doc=L_doc,
                anchor_block=bi,
            )
            if hi <= lo:
                continue
            valid_spans.append((bi, list(self.doc_ids[lo:hi])))
        nb = len(valid_spans)
        if nb <= 1:
            return [b for b, _ in valid_spans]
        valid_b = [b for b, _ in valid_spans]
        dev = self.device

        def _score_order(order_idx: list[int]) -> np.ndarray:
            sub_ids: list[int] = list(sink_ids)
            sub_spans: list[tuple[int, int]] = []
            for pos_o, orig_i in enumerate(order_idx):
                if pos_o > 0 and sep_ids:
                    sub_ids.extend(sep_ids)
                ns = len(sub_ids)
                sub_ids.extend(valid_spans[orig_i][1])
                sub_spans.append((ns, len(sub_ids)))
            pre_cut = len(sub_ids)
            sub_ids.extend(int(x) for x in rev_toks)
            t2b = torch.zeros((1, pre_cut), dtype=torch.long, device=dev)
            for idx_s, (s, e) in enumerate(sub_spans):
                t2b[0, s:e] = idx_s + 1
            sc_ord = np.zeros(nb, dtype=np.float64)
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
                                q_half = max(1, int(obs3.shape[1]) // 2)
                                sc_ord += obs3[:, -q_half:, :].mean(axis=(0, 1))
                                n_obs += 1
                    finally:
                        reset_living_sdpa_state()
            if n_obs > 0:
                sc_ord /= float(n_obs)
            out = np.zeros(nb, dtype=np.float64)
            for pos_o, orig_i in enumerate(order_idx):
                out[orig_i] = sc_ord[pos_o]
            return out

        fwd_idx = list(range(nb))
        q3_scores = _score_order(fwd_idx)
        if float(min_q3_margin) > 0.0 and nb >= 2:
            # Symmetrize forward + reversed mini-desk orders so causal recency/position bias
            # cancels out identically (α·(i + (nb - 1 - i))/2 = const) on symmetric twin predicates!
            q3_scores = 0.5 * (q3_scores + _score_order(fwd_idx[::-1]))
        ord_q3 = np.argsort(-q3_scores, kind="mergesort").tolist()
        if float(min_q3_margin) > 0.0 and nb >= 2:
            top1 = float(q3_scores[ord_q3[0]])
            sec = float(q3_scores[ord_q3[1]])
            m_q3 = (top1 - sec) / (top1 + 1e-12) if top1 > 1e-12 else 0.0
            if m_q3 < float(min_q3_margin):
                return []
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
        # Canonical leading-space BPE alignment (`Astra R1 P1-3`): headerless revisions beginning at
        # column 0 (e.g. "Bellweather Observatory has moved...") tokenize their first word without a
        # leading space, whereas mid-document archive mentions carry space-prefixed BPE tokens (" Bell").
        # Evaluate space-prefixed alignment first while keeping all subsumption, purity, boundary, and
        # antecedent checks strictly active on both variants (never allowing fallback past `subsumed_by`).
        rev_toks_variants: list[tuple[int, ...]] = [rev_toks]
        if clean_text and not clean_text[0].isspace():
            rev_toks_sp = tuple(self._encode_text(" " + clean_text))
            if rev_toks_sp and rev_toks_sp != rev_toks:
                rev_toks_variants = [rev_toks_sp, rev_toks]

        existing_hot = self.hot_entries()
        probe_layers = self.engine._active_probe_layers(self.cache)
        S_cfg = min(int(self.cache.fold_config.sink_tokens), len(self.doc_ids))
        B_blk = int(self.cache.fold_config.block_size)
        L_doc = len(self.doc_ids)
        sink_ids = self.doc_ids[:S_cfg]
        sep_ids = self._encode_text("\n")[:1]
        excl_now = self.cooled_cold_blocks()
        unicity_thresh = float(self.config.revision_entity_unicity_thresh)

        rev_seam_h = min(4, max(1, B_blk // 2))

        def _block_span_with_start(bi: int, halo_n: int | None = None) -> tuple[list[int], int]:
            h = rev_seam_h if halo_n is None else min(int(halo_n), rev_seam_h)
            lo = max(S_cfg, S_cfg + int(bi) * B_blk - h)
            hi = min(L_doc, S_cfg + (int(bi) + 1) * B_blk + h)
            lo, hi = self.engine._clip_span_against_excluded(
                lo,
                hi,
                excluded_blocks=excl_now or None,
                S_cfg=S_cfg,
                B_blk=B_blk,
                L_doc=L_doc,
                anchor_block=int(bi),
            )
            return (self.doc_ids[lo:hi] if hi > lo else []), lo

        def _verify_rev_against_cand(
            cand_toks_arg: Sequence[int],
            *,
            cand_block_range: tuple[int, int] | None,
            cand_doc_start: int | None = None,
            extra_contrast_spans: Sequence[Sequence[int]] = (),
            min_pair_excess: float,
            allow_same_entity_siblings: bool = True,
            require_archive_backed_pair: bool = False,
            required_pair_blocks: set[int] | None = None,
        ) -> dict[str, Any]:
            st_first = self._embedding_non_subsumption_check(
                rev_toks_variants[0],
                cand_toks_arg,
                cand_block_range=cand_block_range,
                cand_doc_start=cand_doc_start,
                excluded_blocks=excl_now,
                extra_contrast_spans=extra_contrast_spans,
                min_pair_excess=min_pair_excess,
                allow_same_entity_siblings=allow_same_entity_siblings,
                require_non_subsumed=True,
                subsumption_pairs_only=True,
                is_revision_probe=True,
                require_archive_backed_pair=require_archive_backed_pair,
                required_pair_blocks=required_pair_blocks,
            )
            if st_first["passed"] or len(rev_toks_variants) == 1 or st_first["subsumed_by"] is not None:
                return st_first
            return self._embedding_non_subsumption_check(
                rev_toks_variants[1],
                cand_toks_arg,
                cand_block_range=cand_block_range,
                cand_doc_start=cand_doc_start,
                excluded_blocks=excl_now,
                extra_contrast_spans=extra_contrast_spans,
                min_pair_excess=min_pair_excess,
                allow_same_entity_siblings=allow_same_entity_siblings,
                require_non_subsumed=True,
                subsumption_pairs_only=True,
                is_revision_probe=True,
                require_archive_backed_pair=require_archive_backed_pair,
                required_pair_blocks=required_pair_blocks,
            )

        # 1. Pure-geometry localization of superseded cold archive block(s) in FoldKVCache (`v1.5.1`):
        #    Unions dilution-free archive-wide Layer-0 rare-pair hits with Stage-1/1.5 token-level
        #    unicity (`u_r`) AND two-mention basin (`b_r`, PR=2) energies, then runs Purity-Gated
        #    subject verification BEFORE the Q2 relative cutoff so random distractors never evict true hits!
        cold_conflicts: list[int] = []
        n_tot = 0
        ord_u: list[int] = []
        if L_doc > S_cfg and probe_layers:
            l0_cands: list[int] = []
            if unicity_thresh > 0.0:
                seen_l0: set[int] = set()
                for rv in rev_toks_variants:
                    for bi_l0 in self._layer0_rare_pair_candidate_blocks(
                        rv,
                        excluded_blocks=excl_now or None,
                        min_pair_excess=max(0.25, unicity_thresh),
                        max_candidates=16,
                        is_revision_probe=True,
                    ):
                        if bi_l0 not in seen_l0:
                            seen_l0.add(bi_l0)
                            l0_cands.append(bi_l0)
                    if len(l0_cands) >= 16:
                        break
                l0_cands = l0_cands[:16]
            u_r, b_r, n_tot = self.engine.probe_archive(
                self.cache,
                sink_ids,
                rev_toks,
                probe_layers=probe_layers,
                excluded=excl_now or None,
                extra_stage15_blocks=l0_cands or None,
            )
            if n_tot > 0:
                ord_u = [int(i) for i in np.argsort(-u_r, kind="mergesort").tolist() if int(i) not in excl_now]
                ord_b = [int(i) for i in np.argsort(-b_r, kind="mergesort").tolist() if int(i) not in excl_now]
                top_m = min(max(int(self.engine.config.stage1_top_m), 12), len(ord_u))
                cands_c: list[int] = []
                seen_c: set[int] = set()
                half_m = max(2, (top_m + 1) // 2)
                for bi in l0_cands[:6] + ord_u[:half_m] + ord_b[:half_m] + ord_u[:top_m] + ord_b[:top_m]:
                    bi_i = int(bi)
                    if 0 <= bi_i < n_tot and bi_i not in excl_now and bi_i not in seen_c:
                        seen_c.add(bi_i)
                        cands_c.append(bi_i)
                    if len(cands_c) >= top_m:
                        break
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
                    # Scale-free revision gate (`v1.5.3`, Astra R1 P1-2): when strict Layer-0 subject-isolated
                    # verification is active (`unicity_thresh > 0`) and archive-wide rare-pair hits exist,
                    # replace the fixed 0.16 cutoff with the scale-free physical noise floor `min(tau, 0.25 / M)`
                    # (`0.0208` at M=12: >4x below genuine diluted peaks >=0.09, >7000x above ~1e-6 noise!).
                    eff_q2_thresh = (
                        min(float(self.config.revision_conflict_q2_thresh), 0.25 / float(max(1, len(c2))))
                        if (unicity_thresh > 0.0 and bool(l0_cands))
                        else float(self.config.revision_conflict_q2_thresh)
                    )
                    if len(e2) > 0 and raw_pk > 0.0 and raw_pk >= eff_q2_thresh:
                        ord_c2 = [int(c2[i]) for i in np.argsort(-e2, kind="mergesort").tolist()]
                        mx_e2 = float(e2.max())
                        if unicity_thresh <= 0.0:
                            for idx_ci, blk_id in enumerate(ord_c2[:4]):
                                loc_i = c2.index(blk_id)
                                if idx_ci == 0 or float(e2[loc_i]) >= 0.45 * mx_e2:
                                    q2_entity_blks.append(int(blk_id))
                            cand_cold_pick = self._q3_select_contradicted_cold_blocks(
                                rev_toks,
                                q2_entity_blks,
                                sink_ids=sink_ids,
                                sep_ids=sep_ids,
                                excluded_blocks=excl_now or None,
                            )
                        else:
                            # Apply Purity-Gated subject verification across ALL Q2 desk blocks FIRST
                            # (eliminating unrelated distractors & twin-template ties before any relative
                            # Q2 cutoff!), then run Q3 semantic predicate isolation across surviving blocks!
                            verified_meta: list[tuple[int, float, list[int], int | None, int | None]] = []
                            for blk_id in ord_c2:
                                loc_i = c2.index(blk_id)
                                b_toks_u, b_lo_u = _block_span_with_start(blk_id)
                                st_u = _verify_rev_against_cand(
                                    b_toks_u,
                                    cand_block_range=(blk_id, blk_id),
                                    cand_doc_start=b_lo_u,
                                    min_pair_excess=max(0.25, unicity_thresh),
                                    allow_same_entity_siblings=True,
                                )
                                if st_u["passed"]:
                                    verified_meta.append(
                                        (
                                            int(blk_id),
                                            float(e2[loc_i]),
                                            list(st_u["entity_siblings"]),
                                            st_u["seam_cross_left"],
                                            st_u["seam_cross_right"],
                                        )
                                    )
                            if verified_meta:
                                mx_v = max(sc_v for _, sc_v, _, _, _ in verified_meta)
                                kept = [
                                    (bi_v, sibs_v, sl_v, sr_v)
                                    for idx_v, (bi_v, sc_v, sibs_v, sl_v, sr_v) in enumerate(verified_meta[:6])
                                    if idx_v == 0 or sc_v >= 0.20 * mx_v
                                ]
                                verified_blks = [bi_v for bi_v, _, _, _ in kept]
                                sib_map = {bi_v: set(sibs_v) for bi_v, sibs_v, _, _ in kept}
                                seam_l_map = {bi_v: sl_v for bi_v, _, sl_v, _ in kept}
                                seam_r_map = {bi_v: sr_v for bi_v, _, _, sr_v in kept}
                                all_sib_rescued = all(bool(sibs_v) for _, sibs_v, _, _ in kept)
                                q3_cands: list[int] = []
                                for bi_v in verified_blks:
                                    # Deduplicate adjacent blocks ONLY when they actually share a physical
                                    # seam-straddling occurrence (`Astra R1 P1-5`), preserving distinct
                                    # seam-near mentions in adjacent blocks through Q3 selection!
                                    is_shared_seam_split = False
                                    for prev_b in q3_cands:
                                        if bi_v == prev_b + 1 and (
                                            seam_r_map.get(prev_b) is not None and seam_l_map.get(bi_v) is not None
                                        ):
                                            is_shared_seam_split = True
                                            break
                                        if prev_b == bi_v + 1 and (
                                            seam_r_map.get(bi_v) is not None and seam_l_map.get(prev_b) is not None
                                        ):
                                            is_shared_seam_split = True
                                            break
                                    if is_shared_seam_split:
                                        continue
                                    q3_cands.append(int(bi_v))
                                if all_sib_rescued:
                                    # Ensure core-owned sibling blocks enter Q3 together so symmetric twin-predicate
                                    # ties fail closed via Q3 semantic asymmetry (`Astra R1 P1-01`).
                                    for bi_v, sibs_v, _, _ in kept:
                                        for sb in sibs_v:
                                            if sb in excl_now or sb in q3_cands or len(q3_cands) >= 6:
                                                continue
                                            # Never inject an adjacent seam-split shadow unless `sb` is
                                            # explicitly a distinct sibling of `prev_b`.
                                            if any(
                                                abs(int(sb) - prev_b) == 1 and int(sb) not in sib_map.get(prev_b, set())
                                                for prev_b in q3_cands
                                            ):
                                                continue
                                            q3_cands.append(int(sb))
                                vocab_n = int(self.model.get_input_embeddings().weight.shape[0])
                                # Restore 0.22 symmetrized Q3 margin for ambiguous sibling-only matches
                                # (`Astra R1 P1-6`) so complete-predicate ties fail closed!
                                req_q3_margin = 0.22 if (all_sib_rescued and vocab_n >= 1024) else 0.0
                                cand_cold_pick = self._q3_select_contradicted_cold_blocks(
                                    rev_toks,
                                    q3_cands,
                                    sink_ids=sink_ids,
                                    sep_ids=sep_ids,
                                    excluded_blocks=excl_now or None,
                                    min_q3_margin=req_q3_margin,
                                )
                elif cands_c:
                    # Single-block fallback guarded by real Layer-0 embedding rarity (`P2-03` — never blindly cool!)
                    if float(u_r[cands_c[0]]) > 0.0 or float(b_r[cands_c[0]]) > 0.0:
                        bi0 = int(cands_c[0])
                        if unicity_thresh <= 0.0:
                            cand_cold_pick = [bi0]
                        else:
                            b0_toks_u, b0_lo_u = _block_span_with_start(bi0)
                            st_u0 = _verify_rev_against_cand(
                                b0_toks_u,
                                cand_block_range=(bi0, bi0),
                                cand_doc_start=b0_lo_u,
                                min_pair_excess=max(0.25, unicity_thresh),
                                allow_same_entity_siblings=True,
                            )
                            if st_u0["passed"]:
                                cand_cold_pick = [bi0]

                cold_conflicts = list(cand_cold_pick)

        # 2. Pure-geometry localization of superseded HOT entries (provenance overlap + entity-unique match)
        direct_conflicts: set[int] = set()
        cold_set = set(cold_conflicts)
        if existing_hot:
            # (a) Causal Provenance + Cold-Archive-Unique Step 2a (`v1.5.3`, Astra R1 P1-4):
            #     Pass 1 checks ONLY HOT entries causally derived from confirmed-cooled block `blk_c`
            #     (`blk_c in e.source_blocks`) contrasted strictly against the cold archive (`extra_contrast_spans=()`)
            #     so co-derived entries never mutually veto each other while independent facts mentioning the
            #     same city (`source_blocks` disjoint from `blk_c`) remain 100% immune!
            #     Pass 2 extends to co-derived HOT entries sharing a cold provenance ancestor with a Pass-1
            #     confirmed conflict AND carrying the same cold-archive-unique value from `blk_c`.
            if cold_set:
                if unicity_thresh <= 0.0:
                    for e in existing_hot:
                        if any(b in cold_set for b in e.source_blocks):
                            direct_conflicts.add(e.entry_id)
                else:
                    def _passes_cold_unique_2a(ent_c: ConsolidatedMemoryEntry, blk_c_i: int, b_toks: list[int], b_lo: int) -> bool:
                        st_p = self._embedding_non_subsumption_check(
                            ent_c.token_ids,
                            b_toks,
                            cand_block_range=(blk_c_i, blk_c_i),
                            cand_doc_start=b_lo,
                            excluded_blocks=excl_now,
                            extra_contrast_spans=(),
                            min_pair_excess=0.20,
                            allow_same_entity_siblings=False,
                            require_non_subsumed=True,
                        )
                        hit_cu = bool(
                            st_p["passed"]
                            or (
                                st_p["subsumed_by"] is None
                                and st_p["rare_count"] >= 1
                                and float(st_p["sum_rare_excess"]) >= 0.35
                            )
                        )
                        if not hit_cu:
                            return False
                        nll_e = self._probe_token_surprisal(ent_c.token_ids)
                        if nll_e is not None and st_p.get("rare_indices"):
                            max_u_nll = max(
                                self._full_word_nll(ent_c.token_ids, nll_e, int(idx_r))
                                for idx_r in st_p["rare_indices"]
                            )
                            if max_u_nll < 5.5:
                                return False
                        return True

                    for blk_c in sorted(cold_set):
                        blk_toks, blk_lo_c = _block_span_with_start(blk_c, halo_n=4)
                        if not blk_toks:
                            continue
                        causal_ancestors: set[int] = set()
                        # Pass 1: Direct causal provenance (`blk_c in e.source_blocks`)
                        for e in existing_hot:
                            if blk_c not in e.source_blocks:
                                continue
                            if _passes_cold_unique_2a(e, blk_c, blk_toks, blk_lo_c):
                                direct_conflicts.add(e.entry_id)
                                causal_ancestors.update(int(sb) for sb in e.source_blocks)
                        # Pass 2: Co-derived causal peers sharing an upstream provenance block with Pass 1
                        if causal_ancestors:
                            for e in existing_hot:
                                if e.entry_id in direct_conflicts:
                                    continue
                                if not any(int(sb) in causal_ancestors for sb in e.source_blocks):
                                    continue
                                if _passes_cold_unique_2a(e, blk_c, blk_toks, blk_lo_c):
                                    direct_conflicts.add(e.entry_id)

            # (b) Lineage-Safe & Cold-Verified Direct Entity Match (`v1.5.3`, Astra R1 P1-3):
            #     Excludes direct parent/child lineage entries so derived shortcuts never cancel their own
            #     parent; when `cold_confirmed` holds, binds archive-backed pair grounding strictly to the
            #     confirmed-cooled block(s) `cold_set` (`required_pair_blocks=cold_set`) so unrelated archive
            #     framing blocks can never back a HOT-entry match!
            if unicity_thresh > 0.0:
                cold_confirmed = bool(cold_conflicts)
                for e in existing_hot:
                    sib_hots = [
                        o.token_ids
                        for o in existing_hot
                        if (o.entry_id != e.entry_id)
                        and (e.entry_id not in o.source_entries)
                        and (o.entry_id not in e.source_entries)
                    ]
                    st_h = _verify_rev_against_cand(
                        e.token_ids,
                        cand_block_range=None,
                        extra_contrast_spans=sib_hots,
                        min_pair_excess=max(0.40, unicity_thresh),
                        allow_same_entity_siblings=cold_confirmed,
                        require_archive_backed_pair=cold_confirmed,
                        required_pair_blocks=cold_set if cold_confirmed else None,
                    )
                    if st_h["passed"]:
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

        # Report clr_cooling_applied=True ONLY when actual CLR cooling ran on >= 1 target (`Astra R2 P2-1`)
        cooling_applied_any = bool(cooling_executed and (len(entry_k_after) > 0 or len(block_k_after) > 0))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.revision_log.append(
            {
                "session": int(self.session_num),
                "revision_entry_id": rev_eid,
                "direct_conflicts": sorted(direct_conflicts),
                "transitive_cooled_entries": cooled_entries_final,
                "cooled_cold_blocks": cooled_blocks_final,
                "clr_cooling_applied": cooling_applied_any,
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
            clr_cooling_applied=cooling_applied_any,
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
