"""PortableVault: Fail-closed SHA-256 verified cross-model memory container (Gate 18).

Supports two certified Gate 18 workflows:
  1. **Cross-model / cross-tokenizer portable IR-centroid memory (Gate 18A):**
     Export content-frame M8 pre-RoPE IR block centroids from a source ``FoldKVCache``
     and transport them into a target model's chart via ``CrossModelAligner`` for
     zero-prefill cross-model chunk retrieval (99.0% Top-1 / 100% Top-4 on Qwen3 <-> Llama-3).
  2. **Same-family / Base -> Chat zero-prefill latent transfer (Gate 18B):**
     Export per-layer compressed latents (e.g., DeepSeek MLA 3-bit KIVI) and transfer
     via identity, SO(D) Procrustes, or Ridge affine transport.

Security note (explicitly documented):
  * Uses an unkeyed SHA-256 content integrity digest to detect accidental corruption
    or mismatched manifests fail-closed; this is integrity checking, NOT cryptographic
    authentication against an active adversary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from coherence_llm.foldcore_archive import AffineGaugePacket
from coherence_llm.memory.fold_cache import FoldKVCache
from coherence_llm.portable.chart import CrossModelAligner, l2_normalize

VAULT_SCHEMA = "coherence-vault-v1"


def _compute_digest(meta_core: dict[str, Any], arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(meta_core, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for k in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class PortableVault:
    """Versioned, SHA-256 integrity-verified portable LLM memory vault."""

    source_model: str
    vault_kind: str                           # "ir_centroids" | "mla_latents" | "chart_projected"
    block_size: int
    layer_arrays: dict[int, np.ndarray]       # layer_idx -> float32 array [N_b, d_feat] or [n_kv, N_b, d_h]
    metadata: dict[str, Any] = field(default_factory=dict)
    sha256: str = ""
    # Optional raw action per layer, stored separately from the float32 bank.
    path_packets: dict[int, AffineGaugePacket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for li, packet in self.path_packets.items():
            if type(li) is not int or li not in self.layer_arrays or not isinstance(packet, AffineGaugePacket):
                raise ValueError("Path packet must belong to an existing layer")
            if self.layer_arrays[li].shape[-1] != len(packet.z):
                raise ValueError("Path dimension does not match layer coordinates")
        if not self.sha256:
            self.sha256 = self.compute_sha256()

    def _meta_core(self) -> dict[str, Any]:
        meta = {
            "schema": VAULT_SCHEMA,
            "source_model": self.source_model,
            "vault_kind": self.vault_kind,
            "block_size": int(self.block_size),
            "layers": sorted(int(k) for k in self.layer_arrays.keys()),
            "metadata": self.metadata,
        }
        if self.path_packets:
            meta["path_layers"] = sorted(self.path_packets)
        return meta

    def _packed_arrays(self) -> dict[str, np.ndarray]:
        arrays = {f"layer_{int(li)}": np.asarray(arr, dtype=np.float32) for li, arr in sorted(self.layer_arrays.items())}
        for li, packet in self.path_packets.items():
            arrays[f"path_R_{li}"] = packet.R
            arrays[f"path_z_{li}"] = packet.z
        return arrays

    def compute_sha256(self) -> str:
        return _compute_digest(self._meta_core(), self._packed_arrays())

    def verify_integrity(self) -> bool:
        return self.sha256 == self.compute_sha256()

    @classmethod
    def from_cache(
        cls,
        cache: FoldKVCache,
        *,
        source_model: str = "unknown",
        layers: list[int] | None = None,
        flatten_heads: bool = True,
        metadata: dict[str, Any] | None = None,
        path_packets: dict[int, AffineGaugePacket] | None = None,
    ) -> "PortableVault":
        """Export archived content-frame M8 IR block centroids from a ``FoldKVCache``."""
        selected = layers if layers is not None else list(range(len(cache.layers)))
        out: dict[int, np.ndarray] = {}
        for li in selected:
            layer = cache.get_layer(li)
            cent = layer.extract_ir_centroids(content_frame=True)  # [B, n_kv, N_b, d_h]
            if cent is None:
                continue
            arr = cent[0].float().numpy()  # [n_kv, N_b, d_h]
            if flatten_heads:
                # [N_b, n_kv * d_h] ready for OutOfSampleCRTChart / CrossModelAligner
                n_kv, n_b, d_h = arr.shape
                arr = np.transpose(arr, (1, 0, 2)).reshape(n_b, n_kv * d_h)
            out[int(li)] = arr.astype(np.float32)

        if not out:
            raise ValueError(
                "FoldKVCache has 0 archived blocks to export. "
                "Prefill past sink_tokens + window_size + block_size before exporting a vault."
            )
        meta = dict(metadata or {})
        meta["seq_len"] = cache.get_seq_length()
        meta["flatten_heads"] = bool(flatten_heads)
        meta["radar_mode"] = cache.resolved_radar_mode
        return cls(
            source_model=source_model,
            vault_kind="ir_centroids",
            block_size=cache.fold_config.block_size,
            layer_arrays=out,
            path_packets=dict(path_packets or {}),
            metadata=meta,
        )

    @classmethod
    def from_latents(
        cls,
        latents_by_layer: dict[int, np.ndarray | torch.Tensor],
        *,
        source_model: str = "unknown",
        block_size: int = 1,
        metadata: dict[str, Any] | None = None,
        path_packets: dict[int, AffineGaugePacket] | None = None,
    ) -> "PortableVault":
        """Create a Gate 18B portable latent vault (e.g., DeepSeek MLA compressed KV latents)."""
        out: dict[int, np.ndarray] = {}
        for li, tensor in latents_by_layer.items():
            if isinstance(tensor, torch.Tensor):
                arr = tensor.detach().float().cpu().numpy()
            else:
                arr = np.asarray(tensor, dtype=np.float32)
            out[int(li)] = arr.astype(np.float32)
        return cls(
            source_model=source_model,
            vault_kind="mla_latents",
            block_size=block_size,
            layer_arrays=out,
            path_packets=dict(path_packets or {}),
            metadata=dict(metadata or {}),
        )

    def transport_with_aligner(
        self,
        aligner: CrossModelAligner,
        *,
        layer_idx: int,
    ) -> "PortableVault":
        """Project a layer's exported centroids into a target model's chart via ``CrossModelAligner``."""
        if self.path_packets:
            raise ValueError("Chart projection cannot preserve affine packets. Use a rigid matrix.")
        if layer_idx not in self.layer_arrays:
            raise KeyError(f"Layer {layer_idx} not present in vault (available: {sorted(self.layer_arrays)})")
        X_src = self.layer_arrays[layer_idx]
        if X_src.ndim != 2:
            raise ValueError(f"Expected 2D [N_b, d_feat] centroid matrix, got shape {X_src.shape}")
        Y_dst = aligner.project_src_to_dst(X_src).astype(np.float32)
        meta = dict(self.metadata)
        meta["transported_from"] = self.source_model
        meta["transported_to"] = aligner.dst_name
        meta["source_layer"] = int(layer_idx)
        return PortableVault(
            source_model=aligner.dst_name,
            vault_kind="chart_projected",
            block_size=self.block_size,
            layer_arrays={int(layer_idx): Y_dst},
            metadata=meta,
        )

    def transport_with_matrix(
        self,
        matrices_by_layer: dict[int, np.ndarray],
        *,
        biases_by_layer: dict[int, np.ndarray] | None = None,
        target_model: str = "target",
    ) -> "PortableVault":
        """Transport per-layer latents using SO(D) Procrustes or Ridge affine maps (Gate 18B)."""
        path_packets = {}
        for li, packet in self.path_packets.items():
            if li not in matrices_by_layer or (biases_by_layer is not None and li in biases_by_layer):
                raise ValueError("Every path layer requires a rigid origin-preserving map")
            # The bank uses row vectors Y = X M, hence the column frame is Q = Mᵀ.
            path_packets[li] = packet.rebase(np.asarray(matrices_by_layer[li]).T)
        out: dict[int, np.ndarray] = {}
        for li, arr in self.layer_arrays.items():
            if li not in matrices_by_layer:
                continue
            M = np.asarray(matrices_by_layer[li], dtype=np.float64)
            Y = np.asarray(arr, dtype=np.float64) @ M
            if biases_by_layer is not None and li in biases_by_layer:
                Y = Y + np.asarray(biases_by_layer[li], dtype=np.float64)
            out[li] = Y.astype(np.float32)
        meta = dict(self.metadata)
        meta["transported_from"] = self.source_model
        meta["transported_to"] = target_model
        return PortableVault(
            source_model=target_model,
            vault_kind=self.vault_kind,
            block_size=self.block_size,
            layer_arrays=out,
            path_packets=path_packets,
            metadata=meta,
        )

    def retrieve(
        self,
        target_queries: np.ndarray,
        *,
        layer_idx: int,
        top_k: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query stored chunk representations in target chart space, returning ``(indices, scores)``."""
        if layer_idx not in self.layer_arrays:
            raise KeyError(f"Layer {layer_idx} not present in vault.")
        bank = l2_normalize(self.layer_arrays[layer_idx])
        q = l2_normalize(target_queries)
        if q.ndim == 1:
            q = q[None, :]
        sims = q @ bank.T  # [M, N_b]
        k_eff = min(int(top_k), bank.shape[0])
        idx = np.argsort(-sims, axis=-1)[:, :k_eff]
        scores = np.take_along_axis(sims, idx, axis=-1)
        return idx, scores

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = self._packed_arrays()
        digest = _compute_digest(self._meta_core(), arrays)
        self.sha256 = digest
        envelope = {
            "meta": self._meta_core(),
            "sha256": digest,
        }
        np.savez(p, manifest_json=np.array(json.dumps(envelope, sort_keys=True)), **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> "PortableVault":
        with np.load(Path(path), allow_pickle=False) as z:
            env = json.loads(str(z["manifest_json"].item()))
            arrays = {k: z[k] for k in z.files if k != "manifest_json"}
        meta = env["meta"]
        if meta.get("schema") != VAULT_SCHEMA:
            raise ValueError(f"Unsupported vault schema: {meta.get('schema')!r}")
        expected_sha = str(env["sha256"])
        actual_sha = _compute_digest(meta, arrays)
        if (verify or "path_layers" in meta) and actual_sha != expected_sha:
            raise ValueError(
                f"PortableVault SHA-256 integrity check FAILED: expected {expected_sha[:16]}..., "
                f"got {actual_sha[:16]}..."
            )
        path_layers = meta.get("path_layers", [])
        if (not isinstance(path_layers, list) or any(type(li) is not int for li in path_layers)
                or len(set(path_layers)) != len(path_layers)):
            raise ValueError("Invalid path layer manifest")
        layers = meta.get("layers")
        if (not isinstance(layers, list) or any(type(li) is not int for li in layers)
                or layers != sorted(set(layers))):
            raise ValueError("Invalid layer manifest")
        expected = {f"layer_{li}" for li in layers}
        expected.update(f"path_{key}_{li}" for li in path_layers for key in ("R", "z"))
        if set(arrays) != expected:
            raise ValueError("Incomplete or unexpected vault arrays")
        path_packets = {}
        for li in path_layers:
            r, offset = arrays[f"path_R_{li}"], arrays[f"path_z_{li}"]
            if r.dtype != np.float64 or offset.dtype != np.float64:
                raise ValueError("Path arrays require float64 precision")
            path_packets[li] = AffineGaugePacket(r, offset)
        layer_arrays = {li: arrays[f"layer_{li}"] for li in layers}
        if any(arr.dtype != np.float32 for arr in layer_arrays.values()):
            raise ValueError("Vault bank arrays require float32 precision")
        vault = cls(
            source_model=str(meta["source_model"]),
            vault_kind=str(meta["vault_kind"]),
            block_size=int(meta["block_size"]),
            layer_arrays=layer_arrays,
            metadata=dict(meta.get("metadata", {})),
            sha256=expected_sha,
            path_packets=path_packets,
        )
        if vault._meta_core() != meta:
            raise ValueError("Noncanonical vault metadata")
        return vault
