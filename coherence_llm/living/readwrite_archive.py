"""Single-Owner Bidirectional Archive Provenance & Visibility Mirror (`readwrite_archive.py`).

Layer-1 `Apache-2.0` host metadata & provenance ledger paired with compiled `coherence-core`
`U12` (`create_u11(m > 0)`), obeying the Stage 3 single-owner plasticity boundary (`Astra P1-05`):
  - **ZERO Python `clr_step` / `dK/dt` plasticity loops:** compiled `coherence-core` Stage 2
    (`cc_u7_archive_consolidate`, `cc_u7_archive_patch_or_unfold`, `cc_u7_archive_page`,
    `cc_u7_wavefront`) is the sole owner of coupling plasticity and 3-tier cooling.
  - **`(lineage, page_id)` Keying & Native 3-Tier Semantic Visibility:** keys host metadata
    strictly by `(lineage, page_id)` (`ArchivePageKey`) and reads semantic visibility
    (`HOT` / `COLD_AUDIT` / `RETIRED`) directly from compiled `archive_page(...)` metadata
    (`archive.rs:214` — NEVER inferred from physical `sink` / `cold` slot counts!).
  - **Lossless JSON Metadata Persistence (`to_dict` / `from_dict`):** preserves human-readable
    text labels, provenance tuples, and audit history without duplicating oscillator physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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


class LivingReadWriteFoldCore:
    """Single-owner host metadata & provenance mirror for compiled `coherence-core` Stage-2 archives.

    Contains ZERO Python `clr_step` / `dK/dt` plasticity loops:
      - When bound to a compiled `coherence-core` `U12` handle (`bind_core(org)` /
        `sync_visibility_from_core(org)`), `HOT` / `COLD_AUDIT` / `RETIRED` visibility and
        strength telemetry are read directly from compiled `archive_page(...)` metadata.
      - Offline metadata methods record authoritative tier & provenance transitions
        deterministically without simulating local Python oscillator dynamics.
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
    ) -> None:
        self.pages: list[LivingFoldPage] = []
        self._by_key: dict[ArchivePageKey, LivingFoldPage] = {}
        self.lineage = str(lineage)
        self.k_init = float(k_init)
        self.k_hot = float(k_hot)
        self.k_cold_threshold = float(k_cold_threshold)
        self.write_events: list[dict[str, Any]] = []
        self.cool_events: list[dict[str, Any]] = []

    def _register_page(self, pg: LivingFoldPage) -> int:
        self.pages.append(pg)
        self._by_key[pg.key] = pg
        return pg.page_id

    def get_by_key(self, lineage: str, page_id: int) -> LivingFoldPage | None:
        return self._by_key.get(ArchivePageKey(lineage=str(lineage), page_id=int(page_id)))

    def sync_visibility_from_core(self, core_org: Any, *, lineage: str | None = None) -> dict[str, int]:
        """Synchronize 3-tier semantic visibility (`HOT` / `COLD_AUDIT` / `RETIRED`) directly from
        compiled `coherence-core` `archive_page(...)` metadata (`archive.rs:214`)."""
        eff_lineage = self.lineage if lineage is None else str(lineage)
        counts = {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 0, VISIBILITY_RETIRED: 0}
        fold_c = core_org.fold_counts()
        total = int(getattr(fold_c, "total", len(self.pages)))
        for pid in range(total):
            meta, _, _, direct_sources = core_org.archive_page(pid)
            vis = classify_compiled_page_visibility(meta)
            counts[vis] += 1
            tier = vis.lower()
            strength_f = float(getattr(meta, "strength", 0)) / 1e9
            key = ArchivePageKey(lineage=eff_lineage, page_id=pid)
            pg = self._by_key.get(key)
            if pg is not None:
                pg.tier = tier
                pg.K = strength_f
                if direct_sources and not pg.source_pages:
                    pg.source_pages = tuple(int(s) for s in direct_sources)
        return counts

    def ingest_page(
        self,
        text: str,
        session: int,
        *,
        kind: str = "raw",
        metadata: dict[str, Any] | None = None,
        page_id: int | None = None,
    ) -> int:
        pid = len(self.pages) if page_id is None else int(page_id)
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
        """Record a certainty-gated consolidated shortcut and mark absorbed sources `cold_audit`.

        Performs ZERO Python `clr_step` plasticity simulation; coupling dynamics belong solely
        to compiled `coherence-core` `U12` (`cc_u7_archive_consolidate`).
        """
        cert = float(certainty)
        if cert < float(tau_write):
            self.write_events.append(
                {"session": int(session), "accepted": False, "certainty": round(cert, 4)}
            )
            return None
        pid = len(self.pages)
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
                if 0 <= spid < len(self.pages) and self.pages[spid].tier == "hot":
                    self.pages[spid].K = 0.0
                    self.pages[spid].tier = "cold_audit"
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
        """Record an in-place shortcut patch mirroring compiled `cc_u7_archive_patch_or_unfold`."""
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
        if not (0 <= int(old_shortcut_pid) < len(self.pages)):
            raise IndexError(f"Invalid old_shortcut_pid: {old_shortcut_pid}")
        if not (0 <= int(revision_pid) < len(self.pages)):
            raise IndexError(f"Invalid revision_pid: {revision_pid}")

        old_pg = self.pages[int(old_shortcut_pid)]
        cooled = self.cool_superseded_and_dependents({int(old_shortcut_pid)}, session=session)
        lineage_ids = tuple(
            dict.fromkeys([*old_pg.source_pages, int(old_shortcut_pid), int(revision_pid)])
        )
        pid = len(self.pages)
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
        if sleep_revision and self.pages[int(revision_pid)].tier == "hot":
            self.pages[int(revision_pid)].K = 0.0
            self.pages[int(revision_pid)].tier = "cold_audit"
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
        """Provenance Unfold metadata mirror: mark cold_audit source pages hot without deleting history."""
        woken: list[int] = []
        for pid in sorted(set(int(x) for x in pids)):
            if 0 <= pid < len(self.pages):
                pg = self.pages[pid]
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
        """Transitively mark superseded pages & dependent shortcuts `cold_audit` (or `retired`).

        Preserves every page for full provenance auditability with ZERO Python `clr_step` loops.
        """
        root_set: set[int] = {int(p) for p in superseded_pids if 0 <= int(p) < len(self.pages)}
        to_cool: set[int] = set(root_set)
        changed = True
        while changed:
            changed = False
            for pg in self.pages:
                if pg.page_id not in to_cool and pg.source_pages:
                    if any(sp in to_cool for sp in pg.source_pages):
                        to_cool.add(pg.page_id)
                        changed = True

        cooled: list[int] = []
        for pid in sorted(to_cool):
            pg = self.pages[pid]
            pg.K = 0.0
            pg.tier = "retired" if (retire_roots and pid in root_set) else "cold_audit"
            cooled.append(pid)

        self.cool_events.append({"session": int(session), "cooled_pages": cooled})
        return cooled

    def hot_pages(self) -> list[LivingFoldPage]:
        return [p for p in self.pages if p.tier == "hot"]

    def cold_audit_pages(self) -> list[LivingFoldPage]:
        return [p for p in self.pages if p.tier == "cold_audit"]

    def retired_pages(self) -> list[LivingFoldPage]:
        return [p for p in self.pages if p.tier == "retired"]

    def visibility_counts(self) -> dict[str, int]:
        counts = {VISIBILITY_HOT: 0, VISIBILITY_COLD_AUDIT: 0, VISIBILITY_RETIRED: 0}
        for pg in self.pages:
            counts[pg.semantic_visibility] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "living_readwrite_foldcore_v2_single_owner",
            "lineage": self.lineage,
            "single_owner_plasticity_core": SINGLE_OWNER_PLASTICITY_CORE,
            "has_python_clr_loop": HAS_PYTHON_CLR_LOOP,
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
