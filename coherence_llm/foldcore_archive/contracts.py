"""
Exact Protocol 5 (`FoldCoreArchiveProtocol`) value types and runtime-checkable interface
matching `LIVING_MIND_V01_INTEGRATION_CONTRACT.md` §3.7 verbatim.

Pure stdlib + NumPy only: zero ML frameworks, zero `scipy`, zero `pickle`, zero bare `assert`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]


def _require(cond: bool, msg: str) -> None:
    """Fail-closed runtime invariant check that never vanishes under `python -O`."""
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class ArchivePageDescriptor:
    """Immutable descriptor of one cold-tier folded episodic page."""

    page_id: int
    n_tokens: int
    centroid_cold: Float64Array     # Uncollapsed Cold-Index Coherence Capital centroid
    gauge_fold_op: Float64Array     # Associative R_super in SO(d) for this block
    content_frame_pos: int          # Window-anchored content-frame position (Gate 17D 64K re-basing)
    folded_state_sha256: str
    gauge_fold_offset: Optional[Float64Array] = None  # None denotes an unknown legacy offset


@dataclass(frozen=True)
class PortableVaultHeader:
    """Metadata and O(d)-invariant fingerprint for `platonic-vault-v1` portable archives."""

    format_version: str             # e.g., "platonic-vault-v1"
    ambient_dim: int                # e.g., 128 (Gate 18) or 64 (LivingMind)
    n_pages: int
    anchor_gram_sha256: str         # O(d)-invariant Gram fingerprint
    procrustes_residual: float      # ||Q^T Q - I||_F < 1e-13 on import alignment


@runtime_checkable
class FoldCoreArchiveProtocol(Protocol):
    """
    Organ 12 (`ARCHIVE`): Lossless Two-Tier Virtual Memory & Rigid O(d) Portable Vault.
    - Hot tier: exact active slots; Cold tier: M7+M8 compressed pages + Cold-Index C_p radar
    - Exact eviction barriers & reversible unfold/refold (zero knife-edge lossy truncation!)
    - Gate 18 rigid O(d) Procrustes export/import across distinct bodies or tokenizers
    """

    @property
    def n_retained_pages(self) -> int: ...

    @property
    def cold_index_pr(self) -> float:
        """Participation ratio of Cold-Index Coherence Capital centroids (guards against PR ~ 1.2 collapse)."""
        ...

    def begin_eviction_barrier(self) -> None: ...
    def end_eviction_barrier(self) -> None: ...

    def fold_episode_page(
        self,
        keys: Float64Array,
        values: Float64Array,
        *,
        gauge_fold_op: Optional[Float64Array] = None,
        gauge_fold_offset: Optional[Float64Array] = None,
        content_frame_pos: int = 0,
    ) -> ArchivePageDescriptor:
        """Compress an episode block into Cold tier while maintaining wide Cold-Index C_p geometry."""
        ...

    def radar_select_pages(
        self,
        query_cue: Float64Array,
        *,
        top_k: int = 4,
    ) -> list[ArchivePageDescriptor]:
        """Sub-linear M8 Semantic IVF + Cold-Index Coherence Capital radar retrieval."""
        ...

    def unfold_pages_exact(self, page_ids: Sequence[int]) -> tuple[Float64Array, Float64Array]:
        """Reversibly restore exact Hot-tier `(keys, values)` with content-frame position re-basing."""
        ...

    def refold_pages(self, page_ids: Sequence[int]) -> None: ...

    def export_portable_vault(self, anchor_states: Float64Array) -> tuple[PortableVaultHeader, bytes]:
        """Serialize O(d)-portable memory vault (zero pickle, raw `<f8` + SHA-256)."""
        ...

    def import_portable_vault(
        self,
        vault_bytes: bytes,
        local_anchor_states: Float64Array,
    ) -> PortableVaultHeader:
        """Align foreign vault via closed-form rigid orthogonal Procrustes `Q in O(d)` (`orth < 1e-13`)."""
        ...
