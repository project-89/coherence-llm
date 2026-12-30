"""LivingCache: Session-persistent, fail-closed SHA-256 verified FoldKVCache save/load.

Persists the COMPLETE ``FoldKVCache`` state (hot sinks, sliding window, ALL bit-packed
3-bit KIVI cold archive blocks, 4-bit clean IR radar slabs, dense-early overrides, block
positions, config, and RoPE inv_freq) to disk and reloads it across sessions with zero
re-prefill and fail-closed SHA-256 integrity verification.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import torch

from coherence_llm.memory.fold_cache import FoldKVCache, FoldKVConfig, FoldKVLayer
from coherence_llm.memory.quant import PackedKIVIBlock, ensure_bit_packed_block

LIVING_CACHE_SCHEMA = "coherence-living-cache-v1"


def _pack_kivi_to_dict(blk: PackedKIVIBlock) -> dict[str, Any]:
    return {
        "n_bits": blk.n_bits,
        "group_size": blk.group_size,
        "n_tokens": blk.n_tokens,
        "k_pad": blk.k_pad,
        "bit_packed": blk.bit_packed,
        "head_dim": blk.resolved_head_dim(),
        "v_head_dim": blk.resolved_v_head_dim(),
        "codec": blk.codec,
        "rotate_seed": int(blk.rotate_seed),
        "k_exact": blk.k_exact.detach().cpu().clone() if blk.k_exact is not None else None,
        "v_exact": blk.v_exact.detach().cpu().clone() if blk.v_exact is not None else None,
        "k_codes": blk.k_codes.detach().cpu().clone() if blk.k_codes is not None else None,
        "k_min": blk.k_min.detach().cpu().clone() if blk.k_min is not None else None,
        "k_scale": blk.k_scale.detach().cpu().clone() if blk.k_scale is not None else None,
        "v_codes": blk.v_codes.detach().cpu().clone() if blk.v_codes is not None else None,
        "v_min": blk.v_min.detach().cpu().clone() if blk.v_min is not None else None,
        "v_scale": blk.v_scale.detach().cpu().clone() if blk.v_scale is not None else None,
    }


def _dict_to_pack_kivi(d: dict[str, Any], *, target_device: torch.device | None = None) -> PackedKIVIBlock:
    def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        return t.to(device=target_device) if target_device is not None else t

    blk = PackedKIVIBlock(
        n_bits=d["n_bits"],
        group_size=int(d["group_size"]),
        n_tokens=int(d["n_tokens"]),
        k_pad=int(d["k_pad"]),
        bit_packed=bool(d.get("bit_packed", False)),
        head_dim=int(d.get("head_dim", 0)),
        v_head_dim=int(d.get("v_head_dim", 0)),
        codec=str(d.get("codec", "kivi")),
        rotate_seed=int(d.get("rotate_seed", 1337)),
        k_exact=_mv(d["k_exact"]),
        v_exact=_mv(d["v_exact"]),
        k_codes=_mv(d["k_codes"]),
        k_min=_mv(d["k_min"]),
        k_scale=_mv(d["k_scale"]),
        v_codes=_mv(d["v_codes"]),
        v_min=_mv(d["v_min"]),
        v_scale=_mv(d["v_scale"]),
    )
    # Losslessly migrate legacy unpacked (bit_packed=False) quantized blocks on load
    # so subsequent evictions append into a consistent bit-packed PackedKIVIArena.
    return ensure_bit_packed_block(blk)


def _tensor_cpu(t: torch.Tensor | None) -> torch.Tensor | None:
    return t.detach().cpu().clone() if t is not None else None


def _to_device(t: torch.Tensor | None, dev: torch.device) -> torch.Tensor | None:
    return t.to(device=dev) if t is not None else None


class LivingCache:
    """Session-spanning persistent virtual-memory serializer for ``FoldKVCache``."""

    @staticmethod
    def save(
        cache: FoldKVCache,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
        living_memory: dict[str, Any] | None = None,
    ) -> tuple[Path, str]:
        """Serialize ``FoldKVCache`` (plus optional Phase B4 ``living_memory`` state) with fail-closed SHA-256."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        layers_state: list[dict[str, Any]] = []
        for layer in cache.layers:
            assert isinstance(layer, FoldKVLayer)
            layers_state.append(
                {
                    "layer_idx": layer.layer_idx,
                    "is_global": layer.is_global,
                    "is_dense_override": layer.is_dense_override,
                    "cold_bits": layer.cold_bits,
                    "base_k_unfold": layer.base_k_unfold,
                    "radar_mode": layer.radar_mode,
                    "use_ir_envelope": layer.use_ir_envelope,
                    "envelope_bits": layer.envelope_bits,
                    "total_tokens": layer.total_tokens,
                    "archived_tokens": layer.archived_tokens,
                    "k_sink": _tensor_cpu(layer.k_sink),
                    "v_sink": _tensor_cpu(layer.v_sink),
                    "k_sink_pre": _tensor_cpu(layer.k_sink_pre),
                    "k_window": _tensor_cpu(layer.k_window),
                    "v_window": _tensor_cpu(layer.v_window),
                    "k_window_pre": _tensor_cpu(layer.k_window_pre),
                    "window_positions": _tensor_cpu(layer.window_positions),
                    "cold_blocks": [_pack_kivi_to_dict(b) for b in layer.cold_blocks],
                    "cold_blocks_pre": [_pack_kivi_to_dict(b) for b in layer.cold_blocks_pre],
                    "radar_centroids_pre": layer.radar_centroids_pre.to_cpu_list(),
                    "radar_centroids_lab": layer.radar_centroids_lab.to_cpu_list(),
                    "radar_box_min": layer.radar_box_min.to_cpu_list(),
                    "radar_box_max": layer.radar_box_max.to_cpu_list(),
                    "radar_box_min_pre": layer.radar_box_min_pre.to_cpu_list(),
                    "radar_box_max_pre": layer.radar_box_max_pre.to_cpu_list(),
                    "radar_sub_pre": layer.radar_sub_pre.to_cpu_list(),
                    "radar_sub_lab": layer.radar_sub_lab.to_cpu_list(),
                    "bath_sum_pre": _tensor_cpu(layer._bath_sum_pre),
                    "bath_sum_lab": _tensor_cpu(layer._bath_sum_lab),
                    "sub_bath_sum_pre": _tensor_cpu(layer._sub_bath_sum_pre),
                    "sub_bath_sum_lab": _tensor_cpu(layer._sub_bath_sum_lab),
                    "locked_top_blk": _tensor_cpu(layer._locked_top_blk),
                    "locked_blk_valid": _tensor_cpu(layer._locked_blk_valid),
                    "locked_remaining": int(layer._locked_remaining),
                    "locked_n_b": int(layer._locked_n_b),
                    "block_mean_pos": list(layer.block_mean_pos),
                }
            )

        payload = {
            "schema": LIVING_CACHE_SCHEMA,
            "num_layers": len(cache.layers),
            "head_dim": cache.head_dim,
            "resolved_radar_mode": cache.resolved_radar_mode,
            "fold_config": cache.fold_config.to_dict(),
            "inv_freq": _tensor_cpu(cache.inv_freq),
            "ir_mask": cache.ir_mask.detach().cpu(),
            "metadata": dict(metadata or {}),
            "living_memory": living_memory,
            "layers": layers_state,
        }

        buf = io.BytesIO()
        torch.save(payload, buf)
        raw_bytes = buf.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()

        p.write_bytes(raw_bytes)
        manifest_path = p.with_suffix(p.suffix + ".sha256.json")
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": LIVING_CACHE_SCHEMA,
                    "file": p.name,
                    "sha256": digest,
                    "seq_len": cache.get_seq_length(),
                    "num_layers": len(cache.layers),
                    "metadata": dict(metadata or {}),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return p, digest

    @staticmethod
    def load(
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        verify: bool = True,
    ) -> FoldKVCache:
        """Reload a persisted ``FoldKVCache`` with fail-closed SHA-256 verification."""
        p = Path(path)
        raw_bytes = p.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()

        manifest_path = p.with_suffix(p.suffix + ".sha256.json")
        if verify:
            if not manifest_path.exists():
                raise ValueError(f"Missing SHA-256 manifest {manifest_path} for fail-closed LivingCache.load().")
            man = json.loads(manifest_path.read_text())
            expected_sha = str(man["sha256"])
            if actual_sha != expected_sha:
                raise ValueError(
                    f"LivingCache SHA-256 integrity check FAILED: expected {expected_sha[:16]}..., "
                    f"got {actual_sha[:16]}..."
                )

        payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
        if payload.get("schema") != LIVING_CACHE_SCHEMA:
            raise ValueError(f"Unsupported LivingCache schema: {payload.get('schema')!r}")

        dev = torch.device(device)
        cfg = FoldKVConfig(**payload["fold_config"])
        cold_dev = torch.device("cpu") if cfg.offload_cold_to_cpu else dev
        glob_idx = tuple(int(ls["layer_idx"]) for ls in payload["layers"] if ls["is_global"])
        cache = FoldKVCache(
            num_layers=int(payload["num_layers"]),
            head_dim=int(payload["head_dim"]),
            config=cfg,
            inv_freq=payload["inv_freq"],
            global_layer_indices=glob_idx,
        )
        cache.resolved_radar_mode = str(payload["resolved_radar_mode"])
        cache.ir_mask = payload["ir_mask"].bool()

        for ls in payload["layers"]:
            layer = cache.get_layer(int(ls["layer_idx"]))
            layer.is_dense_override = bool(ls.get("is_dense_override", layer.is_dense_override))
            if "cold_bits" in ls:
                layer.cold_bits = ls["cold_bits"]
            if "base_k_unfold" in ls:
                layer.base_k_unfold = int(ls["base_k_unfold"])
            layer.radar_mode = str(ls["radar_mode"])
            layer.use_ir_envelope = bool(ls.get("use_ir_envelope", layer.use_ir_envelope))
            layer.envelope_bits = int(ls.get("envelope_bits", layer.envelope_bits))
            layer.total_tokens = int(ls["total_tokens"])
            layer.archived_tokens = int(ls["archived_tokens"])
            layer.k_sink = _to_device(ls["k_sink"], dev)
            layer.v_sink = _to_device(ls["v_sink"], dev)
            layer.k_sink_pre = _to_device(ls["k_sink_pre"], dev)
            layer.k_window = _to_device(ls["k_window"], dev)
            layer.v_window = _to_device(ls["v_window"], dev)
            layer.k_window_pre = _to_device(ls["k_window_pre"], dev)
            layer.window_positions = _to_device(ls["window_positions"], torch.device("cpu"))
            if layer.is_dense_override and layer.k_window is not None and layer.v_window is not None:
                layer._dense_k_buf = layer.k_window
                layer._dense_v_buf = layer.v_window
                layer._dense_cap = int(layer.k_window.shape[2])

            layer.cold_blocks.clear()
            for b in ls["cold_blocks"]:
                layer.cold_blocks.append(_dict_to_pack_kivi(b, target_device=cold_dev))
            layer.cold_blocks_pre.clear()
            for b in ls["cold_blocks_pre"]:
                layer.cold_blocks_pre.append(_dict_to_pack_kivi(b, target_device=cold_dev))

            pre_dev = dev if (cfg.rebase_positions or cfg.index_mode == "ivf") else cold_dev
            lab_dev = dev if (not cfg.rebase_positions) else cold_dev
            env_pre_dev = dev if cfg.rebase_positions else cold_dev
            env_lab_dev = dev if ((not cfg.rebase_positions) or layer.radar_mode == "content_ir_box") else cold_dev
            layer.radar_centroids_pre.load_from_list(ls["radar_centroids_pre"], target_device=pre_dev)
            layer.radar_centroids_lab.load_from_list(ls["radar_centroids_lab"], target_device=lab_dev)
            layer.radar_box_min.load_from_list(ls["radar_box_min"], target_device=env_lab_dev)
            layer.radar_box_max.load_from_list(ls["radar_box_max"], target_device=env_lab_dev)
            layer.radar_box_min_pre.load_from_list(ls.get("radar_box_min_pre", []), target_device=env_pre_dev)
            layer.radar_box_max_pre.load_from_list(ls.get("radar_box_max_pre", []), target_device=env_pre_dev)
            layer.radar_sub_pre.load_from_list(ls.get("radar_sub_pre", []), target_device=pre_dev)
            layer.radar_sub_lab.load_from_list(ls.get("radar_sub_lab", []), target_device=lab_dev)
            if "bath_sum_pre" in ls or "bath_sum_lab" in ls:
                layer._bath_sum_pre = _to_device(ls.get("bath_sum_pre"), pre_dev)
                layer._bath_sum_lab = _to_device(ls.get("bath_sum_lab"), lab_dev)
                if "sub_bath_sum_pre" in ls or "sub_bath_sum_lab" in ls:
                    layer._sub_bath_sum_pre = _to_device(ls.get("sub_bath_sum_pre"), pre_dev)
                    layer._sub_bath_sum_lab = _to_device(ls.get("sub_bath_sum_lab"), lab_dev)
                else:
                    layer._rebuild_sub_bath_sums()
            else:
                layer._rebuild_bath_sums()
            layer._locked_top_blk = _to_device(ls.get("locked_top_blk"), dev)
            layer._locked_blk_valid = _to_device(ls.get("locked_blk_valid"), dev)
            layer._locked_remaining = int(ls.get("locked_remaining", 0))
            layer._locked_n_b = int(ls.get("locked_n_b", -1))
            layer.block_mean_pos = list(ls["block_mean_pos"])

        # Attach optional Phase B4 persistent living-memory payload directly on the restored cache
        cache.living_memory_state = payload.get("living_memory")
        return cache

    @staticmethod
    def load_with_memory(
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        verify: bool = True,
    ) -> tuple[FoldKVCache, dict[str, Any] | None]:
        """Reload both ``FoldKVCache`` and its SHA-256-verified Phase B4 ``living_memory`` payload."""
        cache = LivingCache.load(path, device=device, verify=verify)
        return cache, getattr(cache, "living_memory_state", None)
