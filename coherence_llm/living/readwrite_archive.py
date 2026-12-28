"""Single-Owner Bidirectional Archive Provenance & Visibility Mirror (`readwrite_archive.py`).

Layer-1 `Apache-2.0` host metadata & provenance ledger paired with compiled `coherence-core`
`U12` (`create_u11(m > 0)`), enforcing the Stage 3 single-owner plasticity boundary
(`Astra P1-05` + `Stage 3B-R2 P1-03`):
  - **ZERO Python `clr_step` / `dK/dt` plasticity loops:** compiled `coherence-core` Stage 2
    (`cc_u7_archive_consolidate`, `cc_u7_archive_patch_or_unfold`, `cc_u7_archive_page`,
    `cc_u7_wavefront`) is the sole owner of coupling plasticity and 3-tier cooling.
  - **Strict Native-Bound Fail-Closed Contract (`P1-03`):** once bound to a compiled `U12` core
    (`core_org=...`, `bind_core(core_org)`, or `sync_visibility_from_core(core_org)`), local
    Python tier/K mutations (`write_consolidation`, `patch_consolidation`, `wake_pages`,
    `cool_superseded_and_dependents`) FAIL CLOSED (`RuntimeError`) so Python mirror counts can
    NEVER diverge from compiled `U12`. Authoritative transitions execute strictly via compiled
    `U12` (`consolidate_via_core`, `patch_via_core`, or direct core calls) followed by
    `sync_visibility_from_core(...)`.
  - **`(lineage, page_id)` Keying & Native 3-Tier Semantic Visibility:** every page lookup
    resolves strictly via `ArchivePageKey(lineage, page_id)` (NEVER positional `self.pages[pid]`)
    and reads semantic visibility (`HOT` / `COLD_AUDIT` / `RETIRED`) directly from compiled
    `archive_page(...)` metadata (`archive.rs:214`).
  - **Isolated Offline Metadata Mode:** when unbound (`core_org is None`), records deterministic
    static provenance metadata for offline serialization/unit tests with ZERO Python CLR loops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

SINGLE_OWNER_PLASTICITY_CORE: bool = True
HAS_PYTHON_CLR_LOOP: bool = False

VISIBILITY_HOT: str = "HOT"
VISIBILITY_COLD_AUDIT: str = "COLD_AUDIT"
VISIBILITY_RETIRED: str = "RETIRED"

_TIER_TO_VISIBILITY: dict[str, str] = {
    "hot": VISIBILITY_HOT,
    "cold_audit": VISIBILITY_COLD_AUDIT,
    "retired": VISIBILITY_RETIRED,
}


@dataclass(frozen=True)
class ArchivePageKey:
    """Lineage-scoped archive page identity (`(lineage, page_id)`)."""

    lineage: str
    page_id: int


def classify_compiled_page_visibility(meta: Any) -> str:
    """Map compiled `U11PageC` metadata (`archive.rs:214`) to canonical 3-tier semantic visibility."""
    if int(getattr(meta, "retired", 0)) != 0:
        return VISIBILITY_RETIRED
    if int(getattr(meta, "hot", 0)) != 0:
        return VISIBILITY_HOT
    return VISIBILITY_COLD_AUDIT


@dataclass
class LivingFoldPage:
    """Host text & provenance record mirroring one compiled `coherence-core` archive page."""

    page_id: int
    session: int
    text: str
    K: float = 1.6
    kind: str = "raw"                      # "raw" | "consolidated" | "revision"
    source_pages: tuple[int, ...] = ()     # Causal provenance links for audit & unfold
    tier: str = "hot"                      # "hot" | "cold_audit" | "retired"
    certainty: float = 1.0
    lineage: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> ArchivePageKey:
        return ArchivePageKey(lineage=self.lineage, page_id=int(self.page_id))

    @property
    def semantic_visibility(self) -> str:
        return _TIER_TO_VISIBILITY.get(self.tier, VISIBILITY_COLD_AUDIT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "session": self.session,
            "text": self.text,
            "K": self.K,
            "kind": self.kind,
            "source_pages": list(self.source_pages),
            "tier": self.tier,
            "certainty": self.certainty,
            "lineage": self.lineage,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LivingFoldPage":
        return cls(
            page_id=int(data["page_id"]),
            session=int(data["session"]),
            text=str(data["text"]),
            K=float(data["K"]),
            kind=str(data.get("kind", "raw")),
            source_pages=tuple(int(x) for x in data.get("source_pages", ())),
            tier=str(data.get("tier", "hot")),
            certainty=float(data.get("certainty", 1.0)),
            lineage=str(data.get("lineage", "default")),
            metadata=dict(data.get("metadata", {})),
        )


def _unwrap_native_org(core_or_bridge: Any) -> Any:
    """Accept either a raw `OrganismU7` handle or a bridge exposing `_org` / `raw_handle`."""
    if hasattr(core_or_bridge, "archive_page") and hasattr(core_or_bridge, "fold_counts"):
        return core_or_bridge
    if hasattr(core_or_bridge, "raw_handle"):
        return core_or_bridge.raw_handle
    if hasattr(core_or_bridge, "_org") and core_or_bridge._org is not None:
        return core_or_bridge._org
    raise TypeError(
        f"Expected a compiled coherence-core handle exposing archive_page/fold_counts, got {type(core_or_bridge).__name__}"
    )


class LivingReadWriteFoldCore:
    """Single-owner host metadata & provenance mirror for compiled `coherence-core` Stage-2 archives.

    Contains ZERO Python `clr_step` / `dK/dt` plasticity loops:
      - **Native-Bound Production Mode (`is_native_bound == True`):** bound to a compiled
        `coherence-core` `U12` handle (`create_u11(m > 0)`). Semantic visibility
        (`HOT` / `COLD_AUDIT` / `RETIRED`) and page strengths are read strictly from compiled
        `archive_page(...)` metadata (`archive.rs:214`), every page resolves by
        `(lineage, page_id)` (`ArchivePageKey`), and local-only Python tier mutations
        (`write_consolidation`, `patch_consolidation`, `wake_pages`,
        `cool_superseded_and_dependents`) FAIL CLOSED (`RuntimeError`) so mirror counts can
        never diverge from compiled `U12`.
      - **Isolated Offline Metadata Mode (`is_native_bound == False`):** pure static metadata
        mirror for offline provenance serialization tests with ZERO Python `clr_step` dynamics.
    """

    SINGLE_OWNER_PLASTICITY_CORE: bool = True
    HAS_PYTHON_CLR_LOOP: bool = False

    def __init__(
        self,
        *,
        k_init: float = 1.6,
        k_hot: float = 2.4,
        k_cold_threshold: float = 0.35,
        lineage: str = "default",
        core_org: Any | None = None,
    ) -> None:
        self.pages: list[LivingFoldPage] = []
        self._by_key: dict[ArchivePageKey, LivingFoldPage] = {}
        self.lineage = str(lineage)
        self.k_init = float(k_init)
        self.k_hot = float(k_hot)
        self.k_cold_threshold = float(k_cold_threshold)
        self.write_events: list[dict[str, Any]] = []
        self.cool_events: list[dict[str, Any]] = []
        self._core_org: Any | None = None
        self._core_owner: Any | None = None
        self._bound_lineage: str | None = None
        if core_org is not None:
            self.bind_core(core_org, lineage=self.lineage)

    @property
    def is_native_bound(self) -> bool:
        return self._core_org is not None

    def bind_core(self, core_org: Any, *, lineage: str | None = None) -> dict[str, int]:
        """Bind this archive mirror strictly to a compiled `U12` core and sync all page tiers."""
        native = _unwrap_native_org(core_org)
        if lineage is not None:
            self.lineage = str(lineage)
        self._core_owner = core_org
        self._core_org = native
        self._bound_lineage = self.lineage
        return self.sync_visibility_from_core(native, lineage=self.lineage, bind=False)

    def _require_offline_metadata_mode(self, op_name: str) -> None:
        if self._core_org is not None:
            raise RuntimeError(
                f"Single-owner archive violation: local Python mutation {op_name!r} is forbidden "
                "when bound to compiled coherence-core U12 (`P1-03`). Execute authoritative "
                "transitions through compiled U12 (`consolidate_via_core` / `patch_via_core` / "
                "native archive_consolidate / archive_patch_or_unfold) and sync via "
                "`sync_visibility_from_core(...)`."
            )

    def _register_page(self, pg: LivingFoldPage) -> int:
        if pg.key in self._by_key:
            existing = self._by_key[pg.key]
            idx = self.pages.index(existing)
            self.pages[idx] = pg
        else:
            self.pages.append(pg)
        self._by_key[pg.key] = pg
        return pg.page_id

    def _page_for_id(self, page_id: int, *, lineage: str | None = None) -> LivingFoldPage | None:
        eff_lin = self.lineage if lineage is None else str(lineage)
        return self._by_key.get(ArchivePageKey(lineage=eff_lin, page_id=int(page_id)))

    def get_by_key(self, lineage: str, page_id: int) -> LivingFoldPage | None:
        return self._by_key.get(ArchivePageKey(lineage=str(lineage), page_id=int(page_id)))

    def sync_visibility_from_core(
        self,
        core_org: Any | None = None,
        *,
        lineage: str | None = None,
        bind: bool = True,
    ) -> dict[str, int]:
        """Synchronize 3-tier semantic visibility (`HOT` / `COLD_AUDIT` / `RETIRED`) directly from
        compiled `coherence-core` `archive_page(...)` metadata (`archive.rs:214`).

        Materializes any compiled page missing from the local metadata index and drops any
        uncommitted stale mirror page outside `[0, total)` so `self.visibility_counts()` equals
        the compiled `U12` core identically.
        """
        native = _unwrap_native_org(core_org) if core_org is not None else self._core_org
        if native is None:
            raise RuntimeError("No compiled coherence-core handle provided or bound.")
        if core_org is None:
            bound_lin = self._bound_lineage if self._bound_lineage is not None else self.lineage
            eff_lineage = bound_lin if lineage is None else str(lineage)
            if self._bound_lineage is not None and eff_lineage != self._bound_lineage:
                raise ValueError(
                    f"Cannot sync lineage {eff_lineage!r} from bound core belonging to lineage "
                    f"{self._bound_lineage!r}; pass an explicit core_org or rebind via bind_core(...)."
                )
        else:
            eff_lineage = self.lineage if lineage is None else str(lineage)
        if bind:
            if core_org is not None:
                # Preserve a richer bound bridge/organism owner (holding `_lifetime`/`_leaf_id`)
                # whenever syncing against the exact same underlying native handle (`P1-03`).
                same_native_raw_resync = (
                    self._core_owner is not None
                    and self._core_org is native
                    and core_org is native
                    and self._core_owner is not native
                )
                if not same_native_raw_resync:
                    self._core_owner = core_org
            self._core_org = native
            self.lineage = eff_lineage
            self._bound_lineage = eff_lineage
        counts = {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 0, VISIBILITY_RETIRED: 0}
        fold_c = native.fold_counts()
        total = int(getattr(fold_c, "total", 0))
        valid_keys: set[ArchivePageKey] = set()

        for pid in range(total):
            meta, _, _, direct_sources = native.archive_page(pid)
            vis = classify_compiled_page_visibility(meta)
            counts[vis] += 1
            tier = vis.lower()
            strength_f = float(getattr(meta, "strength", 0)) / 1e9
            cert_f = float(getattr(meta, "certainty", 0)) / 1e9
            kind_code = int(getattr(meta, "kind", 0))
            kind_str = {1: "raw", 2: "consolidated", 3: "revision"}.get(kind_code, f"kind_{kind_code}")
            key = ArchivePageKey(lineage=eff_lineage, page_id=pid)
            valid_keys.add(key)
            pg = self._by_key.get(key)
            if pg is None:
                pg = LivingFoldPage(
                    page_id=pid,
                    session=int(getattr(meta, "epoch", 0)),
                    text="",
                    K=strength_f,
                    kind=kind_str,
                    source_pages=tuple(int(s) for s in direct_sources),
                    tier=tier,
                    certainty=cert_f,
                    lineage=eff_lineage,
                )
                self._register_page(pg)
            else:
                pg.tier = tier
                pg.K = strength_f
                pg.kind = kind_str
                if direct_sources:
                    pg.source_pages = tuple(int(s) for s in direct_sources)

        # Keep lineage mirror strictly aligned with compiled core page table `[0, total)`
        stale_keys = [
            k for k in list(self._by_key.keys()) if k.lineage == eff_lineage and k not in valid_keys
        ]
        for sk in stale_keys:
            stale_pg = self._by_key.pop(sk)
            if stale_pg in self.pages:
                self.pages.remove(stale_pg)

        return counts

    def consolidate_via_core(
        self,
        queries: Sequence[Sequence[float]],
        paths: Sequence[Sequence[int]],
        *,
        text: str = "",
        session: int = 0,
        channels: int = 1,
        energy: int = 1,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, int]]:
        """Execute compiled `U12` `archive_consolidate(...)` and immediately re-sync all tiers."""
        if self._core_org is None:
            raise RuntimeError("consolidate_via_core requires a bound compiled coherence-core U12 handle.")
        pre_total = int(self._core_org.fold_counts().total)
        outcome = self._core_org.archive_consolidate(
            queries, paths, channels=int(channels), energy=int(energy)
        )
        target_lin = self._bound_lineage if self._bound_lineage is not None else self.lineage
        counts = self.sync_visibility_from_core(self._core_org, lineage=target_lin, bind=False)
        post_total = int(self._core_org.fold_counts().total)
        if post_total > pre_total:
            pg = self._page_for_id(post_total - 1, lineage=target_lin)
            if pg is not None:
                if text:
                    pg.text = str(text)
                pg.session = int(session)
                if metadata:
                    pg.metadata.update(dict(metadata))
        return outcome, counts

    def patch_via_core(
        self,
        queries: Sequence[Sequence[float]],
        paths: Sequence[Sequence[int]],
        *,
        old_page: int,
        bad_page: int,
        key_vec: Sequence[float],
        val_vec: Sequence[float],
        lifetime: int | None = None,
        leaf_id: int | None = None,
        revision_text: str = "",
        shortcut_text: str = "",
        session: int = 0,
        channels: int = 1,
        energy: int = 1,
        is_self_emitted: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, int]]:
        """Execute compiled `U12` `archive_patch_or_unfold(...)` and immediately re-sync all tiers."""
        if self._core_org is None:
            raise RuntimeError("patch_via_core requires a bound compiled coherence-core U12 handle.")
        pre_total = int(self._core_org.fold_counts().total)
        owner = self._core_owner
        if lifetime is None:
            eff_lifetime = int(getattr(owner, "_lifetime", getattr(owner, "lifetime", 1)))
        else:
            eff_lifetime = int(lifetime)
        if leaf_id is None:
            owner_leaf = getattr(owner, "_leaf_id", None)
            if isinstance(owner_leaf, int):
                eff_leaf_id = int(owner_leaf)
            else:
                eff_leaf_id = pre_total
        else:
            eff_leaf_id = int(leaf_id)
        outcome = self._core_org.archive_patch_or_unfold(
            queries,
            paths,
            old=int(old_page),
            bad=int(bad_page),
            lifetime=eff_lifetime,
            leaf_id=eff_leaf_id,
            key=list(key_vec),
            value=list(val_vec),
            channels=int(channels),
            energy=int(energy),
            is_self_emitted=bool(is_self_emitted),
        )
        if leaf_id is None and owner is not None and isinstance(getattr(owner, "_leaf_id", None), int):
            setattr(owner, "_leaf_id", int(getattr(owner, "_leaf_id")) + 1)
        target_lin = self._bound_lineage if self._bound_lineage is not None else self.lineage
        counts = self.sync_visibility_from_core(self._core_org, lineage=target_lin, bind=False)
        post_total = int(self._core_org.fold_counts().total)
        if post_total > pre_total:
            rev_pg = self._page_for_id(pre_total, lineage=target_lin)
            if rev_pg is not None:
                if revision_text:
                    rev_pg.text = str(revision_text)
                rev_pg.session = int(session)
            if post_total > pre_total + 1:
                sc_pg = self._page_for_id(post_total - 1, lineage=target_lin)
                if sc_pg is not None:
                    if shortcut_text:
                        sc_pg.text = str(shortcut_text)
                    sc_pg.session = int(session)
                    if metadata:
                        sc_pg.metadata.update(dict(metadata))
        return outcome, counts

    def _next_offline_page_id(self, lineage: str | None = None) -> int:
        eff_lin = self.lineage if lineage is None else str(lineage)
        return max((k.page_id for k in self._by_key if k.lineage == eff_lin), default=-1) + 1

    def attach_page_metadata(
        self,
        page_id: int,
        *,
        text: str = "",
        session: int = 0,
        metadata: dict[str, Any] | None = None,
        lineage: str | None = None,
    ) -> LivingFoldPage:
        """Attach host-only text/provenance annotations to an existing `(lineage, page_id)` record
        without mutating compiled `K` or `tier`."""
        eff_lin = self.lineage if lineage is None else str(lineage)
        pg = self._page_for_id(page_id, lineage=eff_lin)
        if pg is None:
            if self._core_org is not None and eff_lin == self._bound_lineage:
                self.sync_visibility_from_core(self._core_org, lineage=eff_lin, bind=False)
                pg = self._page_for_id(page_id, lineage=eff_lin)
            if pg is None:
                raise KeyError(f"Unknown ArchivePageKey(lineage={eff_lin!r}, page_id={int(page_id)})")
        if text:
            pg.text = str(text)
        pg.session = int(session)
        if metadata:
            pg.metadata.update(dict(metadata))
        return pg

    def ingest_page(
        self,
        text: str,
        session: int,
        *,
        kind: str = "raw",
        metadata: dict[str, Any] | None = None,
        page_id: int | None = None,
    ) -> int:
        if self._core_org is not None:
            if page_id is None:
                raise RuntimeError(
                    "Native-bound ingest_page requires explicit compiled page_id; sync from U12 "
                    "and annotate via `attach_page_metadata(...)` (`P1-03`)."
                )
            target_lin = self._bound_lineage if self._bound_lineage is not None else self.lineage
            self.sync_visibility_from_core(self._core_org, lineage=target_lin, bind=False)
            pg = self.attach_page_metadata(
                int(page_id), text=text, session=session, metadata=metadata, lineage=target_lin
            )
            return pg.page_id
        pid = self._next_offline_page_id(self.lineage) if page_id is None else int(page_id)
        pg = LivingFoldPage(
            page_id=pid,
            session=int(session),
            text=text,
            K=self.k_init,
            kind=kind,
            tier="hot",
            lineage=self.lineage,
            metadata=dict(metadata or {}),
        )
        return self._register_page(pg)

    def write_consolidation(
        self,
        text: str,
        session: int,
        source_pages: tuple[int, ...] | list[int],
        certainty: float,
        *,
        tau_write: float = 0.25,
        sleep_sources: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """Offline metadata-only consolidation record (fails closed when bound to compiled U12)."""
        self._require_offline_metadata_mode("write_consolidation")
        cert = float(certainty)
        if cert < float(tau_write):
            self.write_events.append(
                {"session": int(session), "accepted": False, "certainty": round(cert, 4)}
            )
            return None
        pid = self._next_offline_page_id(self.lineage)
        src_tuple = tuple(int(x) for x in source_pages)
        self._register_page(
            LivingFoldPage(
                page_id=pid,
                session=int(session),
                text=text,
                K=self.k_hot,
                kind="consolidated",
                source_pages=src_tuple,
                tier="hot",
                certainty=cert,
                lineage=self.lineage,
                metadata=dict(metadata or {}),
            )
        )
        slept_ids: list[int] = []
        if sleep_sources and src_tuple:
            for spid in src_tuple:
                spg = self._page_for_id(spid)
                if spg is not None and spg.tier == "hot":
                    spg.K = 0.0
                    spg.tier = "cold_audit"
                    slept_ids.append(spid)
        self.write_events.append(
            {
                "session": int(session),
                "accepted": True,
                "page_id": pid,
                "source_pages": list(src_tuple),
                "slept_sources": slept_ids,
                "certainty": round(cert, 4),
            }
        )
        return pid

    def patch_consolidation(
        self,
        old_shortcut_pid: int,
        revision_pid: int,
        patched_text: str,
        session: int,
        certainty: float,
        *,
        tau_write: float = 0.25,
        sleep_revision: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """Offline metadata-only patch record (fails closed when bound to compiled U12)."""
        self._require_offline_metadata_mode("patch_consolidation")
        cert = float(certainty)
        if cert < float(tau_write):
            self.write_events.append(
                {
                    "session": int(session),
                    "kind": "patch",
                    "accepted": False,
                    "old_shortcut_pid": int(old_shortcut_pid),
                    "revision_pid": int(revision_pid),
                    "certainty": round(cert, 4),
                }
            )
            return None
        old_pg = self._page_for_id(int(old_shortcut_pid))
        if old_pg is None:
            raise IndexError(f"Invalid old_shortcut_pid: {old_shortcut_pid}")
        rev_pg = self._page_for_id(int(revision_pid))
        if rev_pg is None:
            raise IndexError(f"Invalid revision_pid: {revision_pid}")

        cooled = self.cool_superseded_and_dependents({int(old_shortcut_pid)}, session=session)
        lineage_ids = tuple(
            dict.fromkeys([*old_pg.source_pages, int(old_shortcut_pid), int(revision_pid)])
        )
        pid = self._next_offline_page_id(self.lineage)
        self._register_page(
            LivingFoldPage(
                page_id=pid,
                session=int(session),
                text=patched_text,
                K=self.k_hot,
                kind="consolidated",
                source_pages=lineage_ids,
                tier="hot",
                certainty=cert,
                lineage=self.lineage,
                metadata={
                    "patched_from": int(old_shortcut_pid),
                    "revision_pid": int(revision_pid),
                    **dict(metadata or {}),
                },
            )
        )
        slept_rev = False
        if sleep_revision and rev_pg.tier == "hot":
            rev_pg.K = 0.0
            rev_pg.tier = "cold_audit"
            slept_rev = True

        self.write_events.append(
            {
                "session": int(session),
                "kind": "patch",
                "accepted": True,
                "page_id": pid,
                "old_shortcut_pid": int(old_shortcut_pid),
                "revision_pid": int(revision_pid),
                "cooled_pages": cooled,
                "slept_revision": slept_rev,
                "certainty": round(cert, 4),
            }
        )
        return pid

    def wake_pages(self, pids: set[int] | list[int]) -> list[int]:
        """Offline metadata-only provenance unfold (fails closed when bound to compiled U12)."""
        self._require_offline_metadata_mode("wake_pages")
        woken: list[int] = []
        for pid in sorted(set(int(x) for x in pids)):
            pg = self._page_for_id(pid)
            if pg is not None:
                pg.K = self.k_init
                pg.tier = "hot"
                woken.append(pid)
        return woken

    def cool_superseded_and_dependents(
        self,
        superseded_pids: set[int] | list[int],
        session: int,
        *,
        retire_roots: bool = False,
    ) -> list[int]:
        """Offline metadata-only transitive cooling (fails closed when bound to compiled U12)."""
        self._require_offline_metadata_mode("cool_superseded_and_dependents")
        root_set: set[int] = {int(p) for p in superseded_pids if self._page_for_id(int(p)) is not None}
        to_cool: set[int] = set(root_set)
        changed = True
        while changed:
            changed = False
            for pg in self.pages:
                if pg.lineage == self.lineage and pg.page_id not in to_cool and pg.source_pages:
                    if any(sp in to_cool for sp in pg.source_pages):
                        to_cool.add(pg.page_id)
                        changed = True

        cooled: list[int] = []
        for pid in sorted(to_cool):
            pg = self._page_for_id(pid)
            if pg is not None:
                pg.K = 0.0
                pg.tier = "retired" if (retire_roots and pid in root_set) else "cold_audit"
                cooled.append(pid)

        self.cool_events.append({"session": int(session), "cooled_pages": cooled})
        return cooled

    def _scoped_pages(self, lineage: str | None = None) -> list[LivingFoldPage]:
        if lineage is not None:
            eff_lin = str(lineage)
            return [p for p in self.pages if p.lineage == eff_lin]
        if self.is_native_bound:
            eff_lin = self._bound_lineage if self._bound_lineage is not None else self.lineage
            return [p for p in self.pages if p.lineage == eff_lin]
        return list(self.pages)

    def hot_pages(self, *, lineage: str | None = None) -> list[LivingFoldPage]:
        return [p for p in self._scoped_pages(lineage) if p.tier == "hot"]

    def cold_audit_pages(self, *, lineage: str | None = None) -> list[LivingFoldPage]:
        return [p for p in self._scoped_pages(lineage) if p.tier == "cold_audit"]

    def retired_pages(self, *, lineage: str | None = None) -> list[LivingFoldPage]:
        return [p for p in self._scoped_pages(lineage) if p.tier == "retired"]

    def visibility_counts(self, *, lineage: str | None = None) -> dict[str, int]:
        counts = {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 0, VISIBILITY_RETIRED: 0}
        for pg in self._scoped_pages(lineage):
            counts[pg.semantic_visibility] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "living_readwrite_foldcore_v2_single_owner",
            "lineage": self.lineage,
            "single_owner_plasticity_core": SINGLE_OWNER_PLASTICITY_CORE,
            "has_python_clr_loop": HAS_PYTHON_CLR_LOOP,
            "is_native_bound": self.is_native_bound,
            "k_init": self.k_init,
            "k_hot": self.k_hot,
            "k_cold_threshold": self.k_cold_threshold,
            "pages": [p.to_dict() for p in self.pages],
            "write_events": list(self.write_events),
            "cool_events": list(self.cool_events),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LivingReadWriteFoldCore":
        obj = cls(
            k_init=float(data.get("k_init", 1.6)),
            k_hot=float(data.get("k_hot", 2.4)),
            k_cold_threshold=float(data.get("k_cold_threshold", 0.35)),
            lineage=str(data.get("lineage", "default")),
        )
        for p_dict in data.get("pages", ()):
            obj._register_page(LivingFoldPage.from_dict(p_dict))
        obj.write_events = list(data.get("write_events", ()))
        obj.cool_events = list(data.get("cool_events", ()))
        return obj
