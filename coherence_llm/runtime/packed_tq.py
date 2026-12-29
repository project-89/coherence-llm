"""True Bit-Packed Zero-FP16-Weight-Residency Runtime (``v1.0``).

Converts standard ``nn.Linear``, ``SplitUVFactoredLinear``, and ``FactoredLinear`` modules into
permanently bit-packed ``PackedTQLinear`` / ``PackedSplitUVLinear`` / ``PackedFactoredLinear``
modules with exact online activation-side Walsh-Hadamard rotation:

    (Q(W D H) H D) x  ==  Q(W D H) (H (D x))

Because ``H = H^T = H^{-1}`` and ``D = diag(+-1) = D^T = D^{-1}``, weights stay permanently packed
in GPU/host memory (``3``/``4``/``6``-bit sub-byte ``uint8`` or ``8``-bit ``int8`` + FP16 block
scales, zero stored rotation matrices) while only the small incoming activation vector ``x`` is
rotated online in ``O(d log d)``. On CUDA, decode (``M <= 4``) dispatches to fused Triton register
GEMV kernels (``triton_tq_gemv.py``) and prefill (``M > 4``) dispatches to fused Triton row-tile
unpacking (<= ~20 MiB workspace) + cuBLAS TensorCore GEMM.

Also provides fail-closed SHA-256 serialization (``save_packed_model`` / ``load_packed_model``)
that reconstructs models on ``meta`` tensors and loads packed weights directly onto the target
device without ever allocating full FP16 transformer weights in RAM or VRAM.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from coherence_llm.anatomy.scanner import LoheAnatomyReport
from coherence_llm.memory.quant import (
    bitpack_last_dim,
    bitunpack_last_dim,
    packed_dim_size,
    walsh_hadamard_transform,
)
from coherence_llm.model_adapter import get_attention_module, get_output_projection, get_transformer_layers
from coherence_llm.optimize.casimir_asvd import FactoredLinear
from coherence_llm.optimize.split_uv import SplitUVFactoredLinear
from coherence_llm.optimize.tq_quant import (
    _WEIGHT_LM_CENTROIDS,
    WeightQuantReport,
    _build_weight_report,
    _iter_layer_projections,
    _rht_weight_signs,
)
from coherence_llm.runtime.metal_tq import metal_tq_linear
from coherence_llm.runtime.native_tq import native_tq_cpu_linear, native_tq_cuda_linear
from coherence_llm.runtime.triton_tq_gemv import triton_tq_linear

PACKED_MODEL_SCHEMA = "coherence-packed-model-v1"

# Shared tiny L1-resident orthonormal Hadamard matrices H_B (8 KiB for B=64, 32 KiB for B=128)
# so online activation-side WHT executes in 1 single TensorCore GEMM instead of 25 Python butterfly launches!
_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_hadamard_matrix(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(block_size), str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = walsh_hadamard_transform(torch.eye(int(block_size), dtype=torch.float32))
        mat = h.to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def _sha256_file(path: Path, *, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    """Stream SHA-256 digest in fixed chunks so large packed checkpoints never double RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _centroids_tensor(n_bits: int, device: torch.device) -> torch.Tensor:
    if n_bits not in _WEIGHT_LM_CENTROIDS:
        raise ValueError(f"Lloyd-Max centroids defined for n_bits in (2, 3, 4), got {n_bits}")
    return torch.tensor(_WEIGHT_LM_CENTROIDS[n_bits], device=device, dtype=torch.float32)


def _pack_weight_tensor(
    w: torch.Tensor,
    *,
    n_bits: int,
    block_size: int,
    mode: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize & bit-pack ``[out_f, in_f]`` into ``(q_packed, scales_fp16, padded_in)``."""
    if mode not in ("rht_lm", "rht_uniform", "uniform"):
        raise ValueError(f"Unsupported packing mode {mode!r}")
    if n_bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"PackedTQLinear supports n_bits in (2, 3, 4, 6, 8), got {n_bits}")
    if mode == "rht_lm" and n_bits not in (2, 3, 4):
        raise ValueError(f"mode='rht_lm' requires n_bits in (2, 3, 4), got {n_bits}")
    if mode.startswith("rht") and (block_size <= 0 or (block_size & (block_size - 1)) != 0):
        raise ValueError(f"RHT packing requires power-of-2 block_size, got {block_size}")

    rows, cols = int(w.shape[0]), int(w.shape[1])
    pad = (-cols) % block_size
    padded_in = cols + pad
    n_blk = padded_in // block_size

    wf = w.detach().float()
    if pad > 0:
        wf = torch.cat([wf, torch.zeros((rows, pad), device=wf.device, dtype=torch.float32)], dim=1)
    wb = wf.reshape(rows, n_blk, block_size)

    if mode.startswith("rht"):
        signs = _rht_weight_signs(n_blk, block_size, seed=seed, device=wf.device)
        wt = walsh_hadamard_transform(wb * signs)
    else:
        wt = wb

    if mode == "rht_lm":
        cents = _centroids_tensor(n_bits, wf.device)
        bounds = 0.5 * (cents[:-1] + cents[1:])
        sc_f16 = wt.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8).to(torch.float16)
        sc_eff = sc_f16.float().clamp_min(1e-7)
        codes = torch.bucketize(wt / sc_eff, bounds).to(torch.uint8).reshape(rows, padded_in)
        q_packed = bitpack_last_dim(codes, n_bits).contiguous()
        scales = sc_f16.squeeze(-1).contiguous()
        return q_packed, scales, padded_in

    # Symmetric uniform (rht_uniform or uniform)
    qmax = float((1 << (n_bits - 1)) - 1)
    sc_f16 = (wt.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax).to(torch.float16)
    sc_eff = sc_f16.float().clamp_min(1e-7)
    q_signed = torch.round(wt / sc_eff).clamp(-qmax, qmax)
    scales = sc_f16.squeeze(-1).contiguous()
    store_cols = padded_in if mode.startswith("rht") else cols
    if n_bits == 8:
        q_packed = q_signed.to(torch.int8).reshape(rows, padded_in)[:, :store_cols].contiguous()
        return q_packed, scales, padded_in
    q_unsigned = (q_signed + qmax).to(torch.uint8).reshape(rows, padded_in)[:, :store_cols]
    q_packed = bitpack_last_dim(q_unsigned, n_bits).contiguous()
    return q_packed, scales, padded_in


class PackedTQLinear(nn.Module):
    """True bit-packed linear projection with online activation-side Walsh-Hadamard rotation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_bits: int = 4,
        block_size: int = 64,
        mode: str = "rht_lm",
        seed: int = 42,
        has_bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if mode not in ("rht_lm", "rht_uniform", "uniform"):
            raise ValueError(f"Unsupported mode {mode!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_bits = int(n_bits)
        self.block_size = int(block_size)
        self.mode = str(mode)
        self.seed = int(seed)
        self.padded_in = ((self.in_features + self.block_size - 1) // self.block_size) * self.block_size
        self.n_blk = self.padded_in // self.block_size
        self.stored_cols = self.padded_in if self.mode.startswith("rht") else self.in_features
        self.packed_cols = packed_dim_size(self.stored_cols, self.n_bits)

        q_dtype = torch.int8 if self.n_bits == 8 else torch.uint8
        self.register_buffer("q_packed", torch.empty((self.out_features, self.packed_cols), dtype=q_dtype, device=device))
        self.register_buffer("scales", torch.empty((self.out_features, self.n_blk), dtype=torch.float16, device=device))
        if has_bias:
            self.bias = nn.Parameter(torch.empty((self.out_features,), dtype=dtype, device=device), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # Non-persistent runtime caches (0 bytes on disk!)
        self.register_buffer("_signs_cache", None, persistent=False)
        self.register_buffer("_signs_i8_cache", None, persistent=False)
        self.register_buffer("_centroids_cache", None, persistent=False)
        self._last_backend: str = "none"

    def _apply(self, fn, recurse: bool = True):
        # Preserve bit-exact FP16 block scales across ordinary model.float()/bfloat16()/to(...) casts
        orig_scales = self.scales
        super()._apply(fn, recurse=recurse)
        if orig_scales is not None and self.scales is not None and self.scales.dtype != torch.float16:
            target_dev = self.scales.device
            if orig_scales.device.type == "meta" or target_dev.type == "meta":
                self.scales = self.scales.to(dtype=torch.float16)
            else:
                self.scales = orig_scales.to(device=target_dev, dtype=torch.float16)
        return self

    @classmethod
    @torch.no_grad()
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        n_bits: int = 4,
        block_size: int = 64,
        mode: str = "rht_lm",
        seed: int = 42,
    ) -> "PackedTQLinear":
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        dev = weight.device
        dt = weight.dtype
        q_packed, scales, _ = _pack_weight_tensor(weight, n_bits=n_bits, block_size=block_size, mode=mode, seed=seed)
        mod = cls(
            in_f,
            out_f,
            n_bits=n_bits,
            block_size=block_size,
            mode=mode,
            seed=seed,
            has_bias=(bias is not None),
            device=dev,
            dtype=dt,
        )
        mod.q_packed.copy_(q_packed)
        mod.scales.copy_(scales)
        if bias is not None and mod.bias is not None:
            mod.bias.copy_(bias.detach().to(device=dev, dtype=dt))
        return mod

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        n_bits: int = 4,
        block_size: int = 64,
        mode: str = "rht_lm",
        seed: int = 42,
    ) -> "PackedTQLinear":
        return cls.from_weight(
            linear.weight.data,
            linear.bias.data if linear.bias is not None else None,
            n_bits=n_bits,
            block_size=block_size,
            mode=mode,
            seed=seed,
        )

    @property
    def resident_weight_bytes(self) -> int:
        return int(
            self.q_packed.numel() * self.q_packed.element_size()
            + self.scales.numel() * self.scales.element_size()
        )

    @property
    def num_logical_weight_params(self) -> int:
        return int(self.out_features * self.in_features)

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "PackedTQLinear",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "n_bits": self.n_bits,
            "block_size": self.block_size,
            "mode": self.mode,
            "seed": self.seed,
            "has_bias": self.bias is not None,
        }

    def _get_signs(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self._signs_cache is None or self._signs_cache.device != device or self._signs_cache.dtype != dtype:
            self._signs_cache = _rht_weight_signs(self.n_blk, self.block_size, seed=self.seed, device=device).to(dtype=dtype)
        return self._signs_cache

    def _get_signs_i8(self, device: torch.device) -> torch.Tensor:
        buf = self._signs_i8_cache
        if buf is None or buf.device != device or buf.dtype != torch.int8:
            buf = (
                _rht_weight_signs(self.n_blk, self.block_size, seed=self.seed, device=device)
                .to(dtype=torch.int8)
                .reshape(-1)
                .contiguous()
            )
            self._signs_i8_cache = buf
        return buf

    def _get_centroids(self, device: torch.device) -> torch.Tensor | None:
        if self.mode != "rht_lm":
            return None
        if self._centroids_cache is None or self._centroids_cache.device != device:
            self._centroids_cache = _centroids_tensor(self.n_bits, device=device)
        return self._centroids_cache

    def dequantize_rows_rotated(self, n0: int, n1: int, *, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize rows ``[n0:n1]`` in the stored (rotated if RHT) domain -> ``[n1-n0, stored_cols]``."""
        nt = n1 - n0
        if not self.mode.startswith("rht") and self.stored_cols != self.padded_in:
            # Unpadded uniform storage (e.g. low-rank FactoredLinear / SplitUV factors): zero padding bloat!
            sc_exp = self.scales[n0:n1].float().repeat_interleave(self.block_size, dim=1)[:, : self.stored_cols]
            if self.n_bits == 8:
                return (self.q_packed[n0:n1].float() * sc_exp).to(dtype=dtype)
            codes = bitunpack_last_dim(self.q_packed[n0:n1], self.n_bits, self.stored_cols)
            qmax = float((1 << (self.n_bits - 1)) - 1)
            return ((codes.float() - qmax) * sc_exp).to(dtype=dtype)

        sc = self.scales[n0:n1].float().unsqueeze(-1)  # [nt, n_blk, 1]
        if self.n_bits == 8:
            q_f = self.q_packed[n0:n1].float().reshape(nt, self.n_blk, self.block_size)
            return (q_f * sc).reshape(nt, self.padded_in).to(dtype=dtype)

        codes = bitunpack_last_dim(self.q_packed[n0:n1], self.n_bits, self.padded_in)
        if self.mode == "rht_lm":
            cents = self._get_centroids(self.q_packed.device)
            assert cents is not None
            w = cents[codes.long()].reshape(nt, self.n_blk, self.block_size) * sc
            return w.reshape(nt, self.padded_in).to(dtype=dtype)

        qmax = float((1 << (self.n_bits - 1)) - 1)
        w = (codes.float() - qmax).reshape(nt, self.n_blk, self.block_size) * sc
        return w.reshape(nt, self.padded_in).to(dtype=dtype)

    def dequantize_full_weight(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct full ``[out_features, in_features]`` in original domain (for tests/diagnostics)."""
        w_rot = self.dequantize_rows_rotated(0, self.out_features, dtype=torch.float32)
        if self.mode.startswith("rht"):
            signs = self._get_signs(w_rot.device)
            wb = w_rot.reshape(self.out_features, self.n_blk, self.block_size)
            w_rec = (walsh_hadamard_transform(wb) * signs).reshape(self.out_features, self.padded_in)
        else:
            w_rec = w_rot
        return w_rec[:, : self.in_features].to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_prefix = x.shape[:-1]
        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.in_features)
        M = int(x2d.shape[0])
        dev_type = x2d.device.type
        do_rht = self.mode.startswith("rht")
        use_lut = self.mode == "rht_lm"

        # Fast-path native compiled fused kernels (zero extra RHT kernel launches, fused bias!):
        # Priority: CUDA native C++ -> Apple Metal MSL -> CUDA Triton -> CPU native C++17 -> PyTorch tiled fallback
        if self.stored_cols == self.padded_in:
            if dev_type == "cuda":
                native_res = native_tq_cuda_linear(
                    x2d,
                    self.q_packed,
                    self.scales,
                    n_bits=self.n_bits,
                    block_size=self.block_size,
                    use_lut=use_lut,
                    do_rht=do_rht,
                    signs_i8=self._get_signs_i8(x2d.device) if do_rht else None,
                    bias=self.bias,
                    tile_n=2048,
                )
                if native_res is not None:
                    out, backend = native_res
                    self._last_backend = backend
                    return out.reshape(*orig_prefix, self.out_features)
            elif dev_type == "mps":
                metal_res = metal_tq_linear(
                    x2d,
                    self.q_packed,
                    self.scales,
                    n_bits=self.n_bits,
                    block_size=self.block_size,
                    use_lut=use_lut,
                    do_rht=do_rht,
                    signs_i8=self._get_signs_i8(x2d.device) if do_rht else None,
                    bias=self.bias,
                    tile_n=2048,
                )
                if metal_res is not None:
                    out, backend = metal_res
                    self._last_backend = backend
                    return out.reshape(*orig_prefix, self.out_features)
            elif dev_type == "cpu":
                cpu_res = native_tq_cpu_linear(
                    x2d,
                    self.q_packed,
                    self.scales,
                    n_bits=self.n_bits,
                    block_size=self.block_size,
                    use_lut=use_lut,
                    do_rht=do_rht,
                    signs_i8=self._get_signs_i8(x2d.device) if do_rht else None,
                    bias=self.bias,
                )
                if cpu_res is not None:
                    out, backend = cpu_res
                    self._last_backend = backend
                    return out.reshape(*orig_prefix, self.out_features)

        if do_rht:
            if self.padded_in > self.in_features:
                pad = self.padded_in - self.in_features
                x_pad = torch.cat([x2d, torch.zeros((M, pad), device=x2d.device, dtype=orig_dtype)], dim=1)
            else:
                x_pad = x2d
            signs = self._get_signs(x_pad.device, orig_dtype)
            h_mat = _get_hadamard_matrix(self.block_size, x_pad.device, orig_dtype)
            x_rot = torch.matmul(
                (x_pad.reshape(M, self.n_blk, self.block_size) * signs).reshape(-1, self.block_size),
                h_mat,
            ).reshape(M, self.padded_in)
        else:
            x_rot = x2d

        if self.stored_cols == self.padded_in and dev_type == "cuda":
            out = triton_tq_linear(
                x_rot,
                self.q_packed,
                self.scales,
                n_bits=self.n_bits,
                block_size=self.block_size,
                use_lut=use_lut,
                centroids=self._get_centroids(x_rot.device),
                tile_n=2048,
            )
        else:
            out = None
        if out is not None:
            self._last_backend = "triton_gemv" if M <= 4 else "triton_tile"
        else:
            self._last_backend = "pytorch_fallback"
            # Tiled PyTorch fallback (CPU fallback / n_bits=2 / unpadded uniform): never materializes full FP16 weight matrix
            out = torch.empty((M, self.out_features), device=x_rot.device, dtype=orig_dtype)
            step = 1024
            for n0 in range(0, self.out_features, step):
                n1 = min(self.out_features, n0 + step)
                w_tile = self.dequantize_rows_rotated(n0, n1, dtype=orig_dtype)
                out[:, n0:n1] = F.linear(x_rot, w_tile)

        if self.bias is not None:
            out = out + self.bias.to(dtype=orig_dtype)
        return out.reshape(*orig_prefix, self.out_features)


class PackedSplitUVLinear(nn.Module):
    """Bit-packed drop-in replacement for ``SplitUVFactoredLinear`` (zero FP16 linear weights)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ir_linear: PackedTQLinear,
        uv_down: PackedTQLinear,
        uv_up: PackedTQLinear,
        ir_idx: torch.Tensor,
        uv_idx: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.ir_linear = ir_linear
        self.uv_down = uv_down
        self.uv_up = uv_up
        self.register_buffer("ir_idx", ir_idx.detach().clone().to(dtype=torch.long))
        self.register_buffer("uv_idx", uv_idx.detach().clone().to(dtype=torch.long))
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_split_uv(
        cls,
        mod: SplitUVFactoredLinear,
        *,
        nb_ir: int,
        nb_uv: int,
        block_size: int = 64,
        seed: int = 42,
    ) -> "PackedSplitUVLinear":
        ir_mode = "uniform" if nb_ir >= 8 else ("rht_lm" if nb_ir in (2, 3, 4) else "rht_uniform")
        ir_blk = 128 if nb_ir >= 8 else block_size
        ir_lin = PackedTQLinear.from_weight(mod.ir_weight.data, None, n_bits=nb_ir, block_size=ir_blk, mode=ir_mode, seed=seed)
        uv_d = PackedTQLinear.from_weight(mod.uv_down.data, None, n_bits=nb_uv, block_size=64, mode="uniform", seed=seed + 1)
        uv_u = PackedTQLinear.from_weight(mod.uv_up.data, None, n_bits=nb_uv, block_size=64, mode="uniform", seed=seed + 2)
        return cls(
            mod.in_features,
            mod.out_features,
            ir_lin,
            uv_d,
            uv_u,
            mod.ir_idx,
            mod.uv_idx,
            mod.bias.data if mod.bias is not None else None,
        )

    @property
    def resident_weight_bytes(self) -> int:
        return (
            self.ir_linear.resident_weight_bytes
            + self.uv_down.resident_weight_bytes
            + self.uv_up.resident_weight_bytes
        )

    @property
    def num_logical_weight_params(self) -> int:
        return (
            self.ir_linear.num_logical_weight_params
            + self.uv_down.num_logical_weight_params
            + self.uv_up.num_logical_weight_params
        )

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "PackedSplitUVLinear",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "n_ir": int(self.ir_idx.numel()),
            "n_uv": int(self.uv_idx.numel()),
            "ir_linear": self.ir_linear.spec_dict(),
            "uv_down": self.uv_down.spec_dict(),
            "uv_up": self.uv_up.spec_dict(),
            "has_bias": self.bias is not None,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((*x.shape[:-1], self.out_features), device=x.device, dtype=x.dtype)
        out.index_copy_(-1, self.ir_idx, self.ir_linear(x))
        h = self.uv_down(x)
        out.index_copy_(-1, self.uv_idx, self.uv_up(h))
        if self.bias is not None:
            out = out + self.bias.to(dtype=x.dtype)
        return out


class PackedFactoredLinear(nn.Module):
    """Bit-packed drop-in replacement for ``FactoredLinear``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        down: PackedTQLinear,
        up: PackedTQLinear,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.down = down
        self.up = up
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_factored(
        cls,
        mod: FactoredLinear,
        *,
        n_bits: int = 4,
        block_size: int = 64,
        seed: int = 42,
    ) -> "PackedFactoredLinear":
        d_lin = PackedTQLinear.from_weight(
            mod.down.data, None, n_bits=n_bits, block_size=block_size, mode="uniform", seed=seed
        )
        u_lin = PackedTQLinear.from_weight(
            mod.up.data, None, n_bits=n_bits, block_size=block_size, mode="uniform", seed=seed + 1
        )
        return cls(
            mod.in_features,
            mod.out_features,
            d_lin,
            u_lin,
            mod.bias.data if mod.bias is not None else None,
        )

    @property
    def resident_weight_bytes(self) -> int:
        return self.down.resident_weight_bytes + self.up.resident_weight_bytes

    @property
    def num_logical_weight_params(self) -> int:
        return self.down.num_logical_weight_params + self.up.num_logical_weight_params

    def spec_dict(self) -> dict[str, Any]:
        return {
            "kind": "PackedFactoredLinear",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "down": self.down.spec_dict(),
            "up": self.up.spec_dict(),
            "has_bias": self.bias is not None,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.up(self.down(x))
        if self.bias is not None:
            out = out + self.bias.to(dtype=x.dtype)
        return out


def measure_model_resident_bytes(model: nn.Module) -> dict[str, Any]:
    """Measure exact allocated resident bytes of all unique parameters + persistent buffers in RAM/VRAM."""
    seen_ptrs: set[tuple[str, int, int]] = set()
    packed_linear_bytes = 0
    non_linear_bytes = 0
    non_persistent_bytes = 0
    packed_modules = 0

    packed_tensor_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, PackedTQLinear):
            packed_modules += 1
            packed_tensor_ids.add(id(mod.q_packed))
            packed_tensor_ids.add(id(mod.scales))

    non_persist_ids: set[int] = set()
    for mod in model.modules():
        for bname in getattr(mod, "_non_persistent_buffers_set", ()):
            buf = mod._buffers.get(bname)
            if buf is not None:
                non_persist_ids.add(id(buf))

    for t in list(model.parameters()) + list(model.buffers()):
        if t is None or t.device.type == "meta":
            continue
        key = (str(t.device), int(t.data_ptr()), int(t.numel() * t.element_size()))
        if key in seen_ptrs:
            continue
        seen_ptrs.add(key)
        nbytes = int(t.numel() * t.element_size())
        if id(t) in non_persist_ids:
            non_persistent_bytes += nbytes
        elif id(t) in packed_tensor_ids:
            packed_linear_bytes += nbytes
        else:
            non_linear_bytes += nbytes

    total_persist = packed_linear_bytes + non_linear_bytes
    mib = 1024.0 ** 2
    return {
        "packed_tq_modules": packed_modules,
        "packed_linear_bytes": packed_linear_bytes,
        "non_linear_bytes": non_linear_bytes,
        "total_resident_bytes": total_persist,
        "non_persistent_cache_bytes": non_persistent_bytes,
        "packed_linear_mib": round(packed_linear_bytes / mib, 2),
        "non_linear_mib": round(non_linear_bytes / mib, 2),
        "total_resident_mib": round(total_persist / mib, 2),
    }


def _set_layer_proj(layer: nn.Module, name: str, new_mod: nn.Module) -> None:
    if name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(get_attention_module(layer), name, new_mod)
    else:
        setattr(getattr(layer, "mlp"), name, new_mod)


def _clear_dev(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def _packed_report(
    *,
    method: str,
    model: nn.Module,
    modules_quantized: int,
    logical_q_params: int,
    packed_linear_bytes: int,
    unquant_params: int,
    role_bit_summary: dict[str, int],
) -> WeightQuantReport:
    total_params = logical_q_params + unquant_params
    fp16_linear_bytes = logical_q_params * 2
    fp16_total_bytes = total_params * 2
    packed_total_bytes = packed_linear_bytes + unquant_params * 2
    mib = 1024.0 ** 2
    return WeightQuantReport(
        method=method,
        modules_quantized=modules_quantized,
        total_params=total_params,
        quantized_linear_params=logical_q_params,
        unquantized_params=unquant_params,
        packed_linear_bytes=int(packed_linear_bytes),
        packed_total_bytes=int(packed_total_bytes),
        fp16_linear_mib=round(fp16_linear_bytes / mib, 2),
        packed_linear_mib=round(packed_linear_bytes / mib, 2),
        fp16_total_mib=round(fp16_total_bytes / mib, 2),
        packed_total_mib=round(packed_total_bytes / mib, 2),
        avg_linear_bits_effective=round((packed_linear_bytes * 8.0) / max(logical_q_params, 1), 3),
        avg_total_bits_effective=round((packed_total_bytes * 8.0) / max(total_params, 1), 3),
        linear_compression_ratio=round(fp16_linear_bytes / max(packed_linear_bytes, 1), 3),
        total_compression_ratio=round(fp16_total_bytes / max(packed_total_bytes, 1), 3),
        role_bit_summary=dict(role_bit_summary),
    )


def _count_unique_params(model: nn.Module) -> int:
    seen: set[int] = set()
    tot = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += int(p.numel())
    return tot


@torch.no_grad()
def pack_model_stock_uniform_w4(
    model: nn.Module,
    *,
    n_bits: int = 4,
    group_size: int = 128,
) -> WeightQuantReport:
    """Replace all transformer linears in-place with real bit-packed symmetric uniform ``PackedTQLinear``."""
    total_before = _count_unique_params(model)
    layers = get_transformer_layers(model)
    mod_cnt = 0
    q_params = 0
    packed_bytes = 0
    dev = next(model.parameters()).device

    for layer in layers:
        for _role, name, mod in _iter_layer_projections(layer):
            if isinstance(mod, nn.Linear):
                packed = PackedTQLinear.from_linear(mod, n_bits=n_bits, block_size=group_size, mode="uniform", seed=0)
                _set_layer_proj(layer, name, packed)
                q_params += packed.num_logical_weight_params
                packed_bytes += packed.resident_weight_bytes
                mod_cnt += 1
            elif isinstance(mod, SplitUVFactoredLinear):
                ir_l = PackedTQLinear.from_weight(mod.ir_weight.data, None, n_bits=n_bits, block_size=group_size, mode="uniform", seed=0)
                uv_d = PackedTQLinear.from_weight(mod.uv_down.data, None, n_bits=n_bits, block_size=group_size, mode="uniform", seed=0)
                uv_u = PackedTQLinear.from_weight(mod.uv_up.data, None, n_bits=n_bits, block_size=group_size, mode="uniform", seed=0)
                packed_s = PackedSplitUVLinear(mod.in_features, mod.out_features, ir_l, uv_d, uv_u, mod.ir_idx, mod.uv_idx, mod.bias.data if mod.bias is not None else None)
                _set_layer_proj(layer, name, packed_s)
                q_params += packed_s.num_logical_weight_params
                packed_bytes += packed_s.resident_weight_bytes
                mod_cnt += 1
            elif isinstance(mod, FactoredLinear):
                packed_f = PackedFactoredLinear.from_factored(mod, n_bits=n_bits, block_size=group_size, seed=0)
                _set_layer_proj(layer, name, packed_f)
                q_params += packed_f.num_logical_weight_params
                packed_bytes += packed_f.resident_weight_bytes
                mod_cnt += 1

    _clear_dev(dev)
    unquant_params = max(0, total_before - q_params)
    return _packed_report(
        method=f"packed_stock_uniform_w{n_bits}_g{group_size}",
        model=model,
        modules_quantized=mod_cnt,
        logical_q_params=q_params,
        packed_linear_bytes=packed_bytes,
        unquant_params=unquant_params,
        role_bit_summary={"all_transformer_linears": n_bits},
    )


@torch.no_grad()
def pack_model_clr_tq(
    model: nn.Module,
    anatomy_report: LoheAnatomyReport | None = None,
    *,
    bits_attn: int = 4,
    bits_attn_o: int | None = 6,
    bits_ffn_read: int = 4,
    bits_ffn_down: int = 6,
    bits_boundary: int = 8,
    bits_low_kick: int | None = 3,
    low_kick_frac: float = 0.25,
    boundary_first: int = 2,
    boundary_last: int = 2,
    block_size: int = 64,
    seed: int = 42,
    skip_o_proj: bool = False,
) -> WeightQuantReport:
    """Replace transformer projections in-place with true bit-packed ``PackedTQLinear`` / ``PackedSplitUVLinear``.

    Set ``skip_o_proj=True`` when preparing to run ``heal_closed_form_tuning_fork`` on ``o_proj``
    immediately before calling ``pack_o_proj_in_place`` so zero FP16 weights survive after healing.
    """
    total_before = _count_unique_params(model)
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    boundary_set = set(range(min(boundary_first, n_layers))) | set(range(max(0, n_layers - boundary_last), n_layers))
    eff_bits_attn_o = bits_attn if bits_attn_o is None else int(bits_attn_o)

    low_kick_layers: set[int] = set()
    if bits_low_kick is not None and anatomy_report is not None:
        kicks = anatomy_report.head_matrix("rel_write_norm")
        layer_score = [(float(kicks[li].median().item()), li) for li in range(n_layers) if li not in boundary_set]
        layer_score.sort(key=lambda t: (t[0], t[1]))
        n_low = max(1, int(round(len(layer_score) * max(0.0, min(1.0, low_kick_frac)))))
        low_kick_layers = {li for _, li in layer_score[:n_low]}

    mod_cnt = 0
    q_params = 0
    packed_bytes = 0
    dev = next(model.parameters()).device
    role_bits_used: dict[str, int] = {
        "boundary": bits_boundary,
        "attn": bits_attn,
        "attn_o": eff_bits_attn_o,
        "ffn_read": bits_ffn_read,
        "ffn_down": bits_ffn_down,
    }
    if bits_low_kick is not None:
        role_bits_used["low_kick_ffn_read"] = bits_low_kick

    for li, layer in enumerate(layers):
        is_bound = li in boundary_set
        for role, name, mod in _iter_layer_projections(layer):
            if skip_o_proj and role == "attn_o":
                continue
            if is_bound:
                nb = bits_boundary
            elif role == "ffn_down":
                nb = bits_ffn_down
            elif role == "attn_o":
                nb = eff_bits_attn_o
            elif role == "ffn_read":
                nb = bits_low_kick if (bits_low_kick is not None and li in low_kick_layers) else bits_ffn_read
            else:
                nb = bits_attn

            name_salt = {"q_proj": 11, "k_proj": 23, "v_proj": 37, "o_proj": 53, "gate_proj": 71, "up_proj": 89, "down_proj": 107}.get(name, 131)
            s_mod = int(seed) + li * 1009 + name_salt

            if isinstance(mod, nn.Linear):
                if nb >= 8:
                    packed = PackedTQLinear.from_linear(mod, n_bits=nb, block_size=128, mode="uniform", seed=s_mod)
                else:
                    mode = "rht_lm" if nb in (2, 3, 4) else "rht_uniform"
                    packed = PackedTQLinear.from_linear(mod, n_bits=nb, block_size=block_size, mode=mode, seed=s_mod)
                _set_layer_proj(layer, name, packed)
                q_params += packed.num_logical_weight_params
                packed_bytes += packed.resident_weight_bytes
                mod_cnt += 1
            elif isinstance(mod, SplitUVFactoredLinear):
                nb_ir = max(nb, min(6, bits_boundary))
                packed_s = PackedSplitUVLinear.from_split_uv(mod, nb_ir=nb_ir, nb_uv=nb, block_size=block_size, seed=s_mod)
                _set_layer_proj(layer, name, packed_s)
                q_params += packed_s.num_logical_weight_params
                packed_bytes += packed_s.resident_weight_bytes
                mod_cnt += 1
            elif isinstance(mod, FactoredLinear):
                packed_f = PackedFactoredLinear.from_factored(mod, n_bits=nb, seed=s_mod)
                _set_layer_proj(layer, name, packed_f)
                q_params += packed_f.num_logical_weight_params
                packed_bytes += packed_f.resident_weight_bytes
                mod_cnt += 1

    _clear_dev(dev)
    unquant_params = max(0, total_before - q_params)
    tag = f"packed_clr_tq_a{bits_attn}_o{eff_bits_attn_o}_r{bits_ffn_read}_d{bits_ffn_down}_b{bits_boundary}"
    if bits_low_kick is not None:
        tag += f"_lk{bits_low_kick}"
    return _packed_report(
        method=tag,
        model=model,
        modules_quantized=mod_cnt,
        logical_q_params=q_params,
        packed_linear_bytes=packed_bytes,
        unquant_params=unquant_params,
        role_bit_summary=role_bits_used,
    )


@torch.no_grad()
def pack_o_proj_in_place(
    model: nn.Module,
    base_report: WeightQuantReport,
    *,
    bits_attn_o: int = 6,
    bits_boundary: int = 8,
    boundary_first: int = 2,
    boundary_last: int = 2,
    block_size: int = 64,
    seed: int = 42,
) -> WeightQuantReport:
    """Pack remaining ``nn.Linear`` ``o_proj`` layers (e.g. after ``Tuning Fork``) into ``PackedTQLinear``."""
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    boundary_set = set(range(min(boundary_first, n_layers))) | set(range(max(0, n_layers - boundary_last), n_layers))
    dev = next(model.parameters()).device

    added_mods = 0
    added_params = 0
    added_bytes = 0
    for li, layer in enumerate(layers):
        o_proj = get_output_projection(get_attention_module(layer))
        if not isinstance(o_proj, nn.Linear):
            continue
        is_bound = li in boundary_set
        nb = bits_boundary if is_bound else bits_attn_o
        s_mod = int(seed) + li * 1009 + 53
        if nb >= 8:
            packed = PackedTQLinear.from_linear(o_proj, n_bits=nb, block_size=128, mode="uniform", seed=s_mod)
        else:
            mode = "rht_lm" if nb in (2, 3, 4) else "rht_uniform"
            packed = PackedTQLinear.from_linear(o_proj, n_bits=nb, block_size=block_size, mode=mode, seed=s_mod)
        _set_layer_proj(layer, "o_proj", packed)
        added_mods += 1
        added_params += packed.num_logical_weight_params
        added_bytes += packed.resident_weight_bytes

    _clear_dev(dev)
    role_summary = dict(base_report.role_bit_summary)
    role_summary["attn_o"] = bits_attn_o
    return _packed_report(
        method=f"{base_report.method}_healed_o{bits_attn_o}",
        model=model,
        modules_quantized=base_report.modules_quantized + added_mods,
        logical_q_params=base_report.quantized_linear_params + added_params,
        packed_linear_bytes=base_report.packed_linear_bytes + added_bytes,
        unquant_params=max(0, base_report.unquantized_params - added_params),
        role_bit_summary=role_summary,
    )


def _set_nested_module(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _build_empty_packed_module(spec: dict[str, Any], *, device: torch.device | str, dtype: torch.dtype) -> nn.Module:
    kind = spec["kind"]
    if kind == "PackedTQLinear":
        return PackedTQLinear(
            spec["in_features"],
            spec["out_features"],
            n_bits=spec["n_bits"],
            block_size=spec["block_size"],
            mode=spec["mode"],
            seed=spec["seed"],
            has_bias=bool(spec["has_bias"]),
            device=device,
            dtype=dtype,
        )
    if kind == "PackedSplitUVLinear":
        ir_l = _build_empty_packed_module(spec["ir_linear"], device=device, dtype=dtype)
        uv_d = _build_empty_packed_module(spec["uv_down"], device=device, dtype=dtype)
        uv_u = _build_empty_packed_module(spec["uv_up"], device=device, dtype=dtype)
        assert isinstance(ir_l, PackedTQLinear) and isinstance(uv_d, PackedTQLinear) and isinstance(uv_u, PackedTQLinear)
        ir_idx = torch.empty((spec["n_ir"],), dtype=torch.long, device=device)
        uv_idx = torch.empty((spec["n_uv"],), dtype=torch.long, device=device)
        bias = torch.empty((spec["out_features"],), dtype=dtype, device=device) if spec["has_bias"] else None
        return PackedSplitUVLinear(spec["in_features"], spec["out_features"], ir_l, uv_d, uv_u, ir_idx, uv_idx, bias)
    if kind == "PackedFactoredLinear":
        d_l = _build_empty_packed_module(spec["down"], device=device, dtype=dtype)
        u_l = _build_empty_packed_module(spec["up"], device=device, dtype=dtype)
        assert isinstance(d_l, PackedTQLinear) and isinstance(u_l, PackedTQLinear)
        bias = torch.empty((spec["out_features"],), dtype=dtype, device=device) if spec["has_bias"] else None
        return PackedFactoredLinear(spec["in_features"], spec["out_features"], d_l, u_l, bias)
    raise ValueError(f"Unknown packed module kind {kind!r}")


def save_packed_model(
    model: nn.Module,
    out_dir: str | Path,
    *,
    tokenizer: Any | None = None,
    quant_report: WeightQuantReport | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Serialize a packed model to ``out_dir`` with fail-closed SHA-256 integrity manifest."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "config"):
        model.config.save_pretrained(out)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)

    # Record packed module replacement map (top-level packed containers only)
    packed_modules_map: dict[str, dict[str, Any]] = {}
    skip_prefixes: list[str] = []
    for name, mod in model.named_modules():
        if any(name.startswith(pref + ".") for pref in skip_prefixes):
            continue
        if isinstance(mod, (PackedSplitUVLinear, PackedFactoredLinear)):
            packed_modules_map[name] = mod.spec_dict()
            skip_prefixes.append(name)
        elif isinstance(mod, PackedTQLinear):
            packed_modules_map[name] = mod.spec_dict()

    # Record per-layer compacted attention head metadata (for physical GQA compaction fidelity!)
    attn_overrides: dict[str, dict[str, int]] = {}
    for li, layer in enumerate(get_transformer_layers(model)):
        attn = get_attention_module(layer)
        ov: dict[str, int] = {}
        for attr in ("num_heads", "num_key_value_heads", "num_key_value_groups", "head_dim"):
            val = getattr(attn, attr, None)
            if isinstance(val, int):
                ov[attr] = int(val)
        if ov:
            attn_overrides[str(li)] = ov

    # Deduplicate tied weights (e.g. lm_head.weight <-> model.embed_tokens.weight) for safetensors
    raw_sd = model.state_dict()
    tensors_to_save: dict[str, torch.Tensor] = {}
    ptr_to_name: dict[tuple[str, int, tuple[int, ...], str], str] = {}
    tied_weights: dict[str, str] = {}
    for k, v in raw_sd.items():
        ptr_key = (str(v.device), int(v.data_ptr()), tuple(v.shape), str(v.dtype))
        if ptr_key in ptr_to_name:
            tied_weights[k] = ptr_to_name[ptr_key]
        else:
            ptr_to_name[ptr_key] = k
            tensors_to_save[k] = v.detach().cpu().contiguous()

    weights_path = out / "packed_weights.safetensors"
    save_file(tensors_to_save, str(weights_path))
    del tensors_to_save, raw_sd
    gc.collect()
    sha256 = _sha256_file(weights_path)

    manifest = {
        "schema": PACKED_MODEL_SCHEMA,
        "weights_file": weights_path.name,
        "weights_sha256": sha256,
        "weights_bytes": weights_path.stat().st_size,
        "packed_modules": packed_modules_map,
        "tied_weights": tied_weights,
        "attn_overrides": attn_overrides,
        "resident_bytes_at_save": measure_model_resident_bytes(model),
        "quant_report": quant_report.to_dict() if quant_report is not None else None,
        "metadata": dict(metadata or {}),
    }
    (out / "clr_pack_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return out, sha256


def load_packed_model(
    pack_dir: str | Path,
    *,
    device: torch.device | str = "auto",
    dtype: torch.dtype = torch.float16,
    verify: bool = True,
    load_tokenizer: bool = True,
) -> tuple[nn.Module, Any | None, dict[str, Any]]:
    """Load a packed model directly into target RAM/VRAM with ZERO FP16 transformer weight allocation."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    pdir = Path(pack_dir)
    man_path = pdir / "clr_pack_manifest.json"
    if not man_path.exists():
        raise ValueError(f"Missing manifest {man_path}")
    manifest = json.loads(man_path.read_text())
    if manifest.get("schema") != PACKED_MODEL_SCHEMA:
        raise ValueError(f"Unsupported packed model schema: {manifest.get('schema')!r}")

    weights_path = pdir / manifest["weights_file"]
    if verify:
        if not weights_path.exists():
            raise ValueError(f"Missing weights file {weights_path}")
        actual_sha = _sha256_file(weights_path)
        expected_sha = str(manifest["weights_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"Packed model SHA-256 verification FAILED: expected {expected_sha[:16]}..., got {actual_sha[:16]}..."
            )

    if str(device) == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(device)

    cfg = AutoConfig.from_pretrained(pdir)
    # 1. Construct zero-memory meta skeleton
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)

    # 2. Swap packed module skeletons on meta BEFORE materializing ANY linear weights!
    for qualname, spec in manifest["packed_modules"].items():
        _set_nested_module(model, qualname, _build_empty_packed_module(spec, device="meta", dtype=dtype))

    # 3. Restore any compacted per-layer GQA head attributes
    layers = get_transformer_layers(model)
    for li_str, ov in manifest.get("attn_overrides", {}).items():
        attn = get_attention_module(layers[int(li_str)])
        for attr, val in ov.items():
            if hasattr(attn, attr):
                setattr(attn, attr, int(val))

    # 4. Re-initialize non-persistent rotary embedding modules directly on dev (never stored in state_dict!)
    #    NOTE: We deliberately skip model.to_empty(device=dev) so assign=True binds loaded safetensors
    #    storage directly onto the meta skeleton with 1.0x peak memory (zero 2x duplication!).
    for qualname, mod in list(model.named_modules()):
        if hasattr(mod, "inv_freq") and not any(True for _ in mod.parameters()):
            try:
                fresh = type(mod)(config=cfg, device=dev)
                _set_nested_module(model, qualname, fresh)
            except Exception:
                try:
                    fresh = type(mod)(cfg).to(device=dev)
                    _set_nested_module(model, qualname, fresh)
                except Exception:
                    pass

    # 5. Stream packed safetensors directly into target device and assign directly onto meta skeleton (1.0x peak!)
    load_dev = str(dev) if dev.type in ("cpu", "cuda") else "cpu"
    sd = load_file(str(weights_path), device=load_dev)
    if load_dev != str(dev):
        for k in list(sd.keys()):
            sd[k] = sd[k].to(device=dev)

    # Cast non-packed floating tensors (embeddings, norms, biases) BEFORE aliasing tied weights (0 duplicate alloc!)
    for k in list(sd.keys()):
        v = sd[k]
        if v.is_floating_point() and not k.endswith(".scales") and v.dtype != dtype:
            sd[k] = v.to(dtype=dtype)

    # Restore tied weights before assign
    for alias_k, src_k in manifest.get("tied_weights", {}).items():
        if src_k in sd and alias_k not in sd:
            sd[alias_k] = sd[src_k]

    missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
    del sd
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"

    # Verify zero unmaterialized meta tensors survive
    stray_meta = [
        name
        for name, t in list(model.named_parameters()) + list(model.named_buffers())
        if t is not None and t.device.type == "meta"
    ]
    if stray_meta:
        raise RuntimeError(f"Unmaterialized meta tensors after packed load: {stray_meta[:8]}")

    # Re-bind tied Parameter objects so data_ptr stays truly shared (0 duplicate memory)
    if manifest.get("tied_weights") and hasattr(model, "tie_weights"):
        model.tie_weights()

    for p in model.parameters():
        p.requires_grad_(False)
    model._coherence_weights_sha256 = str(manifest["weights_sha256"])
    model.eval()
    tok = None
    if load_tokenizer:
        try:
            tok = AutoTokenizer.from_pretrained(pdir)
        except Exception:
            tok = None
    return model, tok, manifest


@torch.no_grad()
def pack_hf_checkpoint_streaming(
    model_id_or_dir: str | Path,
    out_dir: str | Path,
    *,
    preset: str = "role",
    bits_attn: int = 4,
    bits_attn_o: int = 6,
    bits_ffn_read: int = 4,
    bits_ffn_down: int = 6,
    bits_boundary: int = 8,
    boundary_first: int = 2,
    boundary_last: int = 2,
    block_size: int = 64,
    seed: int = 42,
    pack_device: torch.device | str = "auto",
    dtype: torch.dtype = torch.float16,
) -> tuple[Path, str, dict[str, Any]]:
    """Stream-pack a HuggingFace safetensors checkpoint ONE tensor at a time (tiny host RAM!).

    Never allocates full FP16 model weights in RAM or VRAM, allowing a 12 GiB RAM host to pack
    8B–14B checkpoints cleanly. Presets:
      - ``"matched"``: flat 4-bit RHT+Lloyd-Max G128 across all transformer linears (4.125 b/w).
      - ``"role"``: Coherence tensor-role protection (4b QKV/FFN-read, 6b down_proj+o_proj, 8b boundary).
      - ``"stock_w4"``: flat uniform symmetric group-128 INT4 control (4.125 b/w).
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoTokenizer

    if preset == "matched":
        bits_attn = bits_attn_o = bits_ffn_read = bits_ffn_down = bits_boundary = 4
        boundary_first = boundary_last = 0
        block_size = 128
    elif preset == "stock_w4":
        bits_attn = bits_attn_o = bits_ffn_read = bits_ffn_down = bits_boundary = 4
        boundary_first = boundary_last = 0
        block_size = 128
    elif preset != "role":
        raise ValueError(f"Unsupported preset {preset!r}; expected 'role', 'matched', or 'stock_w4'")

    src = Path(model_id_or_dir)
    if not src.exists():
        src = Path(
            snapshot_download(
                str(model_id_or_dir),
                allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
            )
        )

    cfg = AutoConfig.from_pretrained(src)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0))
    boundary_set = set(range(min(boundary_first, n_layers))) | set(range(max(0, n_layers - boundary_last), n_layers))

    if str(pack_device) == "auto":
        pdev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        pdev = torch.device(pack_device)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(out)
    try:
        tok = AutoTokenizer.from_pretrained(src)
        tok.save_pretrained(out)
    except Exception:
        pass

    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text())
        weight_map: dict[str, str] = idx["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            shard_to_keys.setdefault(shard, []).append(k)
    else:
        single = src / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index found in {src}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            shard_to_keys = {"model.safetensors": list(f.keys())}

    all_keys = {k for ks in shard_to_keys.values() for k in ks}
    proj_salts = {
        "q_proj": (11, "attn_qkv"),
        "k_proj": (23, "attn_qkv"),
        "v_proj": (37, "attn_qkv"),
        "o_proj": (53, "attn_o"),
        "gate_proj": (71, "ffn_read"),
        "up_proj": (89, "ffn_read"),
        "down_proj": (107, "ffn_down"),
    }

    tensors_to_save: dict[str, torch.Tensor] = {}
    packed_modules_map: dict[str, dict[str, Any]] = {}
    tied_weights: dict[str, str] = {}
    logical_q_params = 0
    packed_linear_bytes = 0
    unquant_params = 0
    mod_cnt = 0

    for shard_name, keys in shard_to_keys.items():
        with safe_open(str(src / shard_name), framework="pt", device="cpu") as f:
            for k in keys:
                # Match `<prefix>.layers.<li_str>.<submod>.<proj_name>.weight`
                parts = k.split(".")
                is_proj_weight = (
                    len(parts) >= 5
                    and parts[-1] == "weight"
                    and parts[-2] in proj_salts
                    and parts[-3] in ("self_attn", "mlp")
                    and parts[-4].isdigit()
                )
                if is_proj_weight:
                    li = int(parts[-4])
                    proj_name = parts[-2]
                    qualname = ".".join(parts[:-1])
                    salt, role = proj_salts[proj_name]
                    w_cpu = f.get_tensor(k)
                    rows, cols = int(w_cpu.shape[0]), int(w_cpu.shape[1])
                    is_bound = li in boundary_set
                    if preset == "stock_w4":
                        nb = 4
                        blk_sz = 128
                        mode = "uniform"
                        s_mod = 0
                    else:
                        if is_bound:
                            nb = bits_boundary
                        elif role == "ffn_down":
                            nb = bits_ffn_down
                        elif role == "attn_o":
                            nb = bits_attn_o
                        elif role == "ffn_read":
                            nb = bits_ffn_read
                        else:
                            nb = bits_attn
                        s_mod = int(seed) + li * 1009 + salt
                        if nb >= 8:
                            mode = "uniform"
                            blk_sz = 128
                        else:
                            mode = "rht_lm" if nb in (2, 3, 4) else "rht_uniform"
                            blk_sz = block_size

                    w_work = w_cpu.to(device=pdev, dtype=dtype)
                    q_packed, scales, _ = _pack_weight_tensor(
                        w_work, n_bits=nb, block_size=blk_sz, mode=mode, seed=s_mod
                    )
                    q_cpu = q_packed.cpu().contiguous()
                    s_cpu = scales.cpu().contiguous()
                    del w_work, w_cpu, q_packed, scales

                    tensors_to_save[f"{qualname}.q_packed"] = q_cpu
                    tensors_to_save[f"{qualname}.scales"] = s_cpu
                    has_bias = f"{qualname}.bias" in all_keys
                    packed_modules_map[qualname] = {
                        "kind": "PackedTQLinear",
                        "in_features": cols,
                        "out_features": rows,
                        "n_bits": nb,
                        "block_size": blk_sz,
                        "mode": mode,
                        "seed": s_mod,
                        "has_bias": has_bias,
                    }
                    logical_q_params += rows * cols
                    packed_linear_bytes += int(q_cpu.numel() * q_cpu.element_size() + s_cpu.numel() * s_cpu.element_size())
                    mod_cnt += 1
                else:
                    t_cpu = f.get_tensor(k)
                    if t_cpu.is_floating_point():
                        t_cpu = t_cpu.to(dtype=dtype)
                    tensors_to_save[k] = t_cpu.contiguous()
                    unquant_params += int(t_cpu.numel())
        _clear_dev(pdev)

    if getattr(cfg, "tie_word_embeddings", False):
        has_emb = "model.embed_tokens.weight" in tensors_to_save
        has_head = "lm_head.weight" in tensors_to_save
        if has_emb and has_head:
            emb_t = tensors_to_save["model.embed_tokens.weight"]
            head_t = tensors_to_save["lm_head.weight"]
            if emb_t.shape == head_t.shape and torch.equal(emb_t, head_t):
                del tensors_to_save["lm_head.weight"]
                unquant_params -= int(head_t.numel())
                tied_weights["lm_head.weight"] = "model.embed_tokens.weight"
        elif has_head and not has_emb:
            tensors_to_save["model.embed_tokens.weight"] = tensors_to_save.pop("lm_head.weight")
            tied_weights["lm_head.weight"] = "model.embed_tokens.weight"
        elif has_emb and not has_head:
            tied_weights["lm_head.weight"] = "model.embed_tokens.weight"

    weights_path = out / "packed_weights.safetensors"
    save_file(tensors_to_save, str(weights_path))
    del tensors_to_save
    gc.collect()
    sha256 = _sha256_file(weights_path)

    total_params = logical_q_params + unquant_params
    fp16_lin = logical_q_params * 2
    fp16_tot = total_params * 2
    packed_tot = packed_linear_bytes + unquant_params * 2
    mib = 1024.0 ** 2
    qrep = WeightQuantReport(
        method=f"stream_packed_{preset}",
        modules_quantized=mod_cnt,
        total_params=total_params,
        quantized_linear_params=logical_q_params,
        unquantized_params=unquant_params,
        packed_linear_bytes=packed_linear_bytes,
        packed_total_bytes=packed_tot,
        fp16_linear_mib=round(fp16_lin / mib, 2),
        packed_linear_mib=round(packed_linear_bytes / mib, 2),
        fp16_total_mib=round(fp16_tot / mib, 2),
        packed_total_mib=round(packed_tot / mib, 2),
        avg_linear_bits_effective=round((packed_linear_bytes * 8.0) / max(logical_q_params, 1), 3),
        avg_total_bits_effective=round((packed_tot * 8.0) / max(total_params, 1), 3),
        linear_compression_ratio=round(fp16_lin / max(packed_linear_bytes, 1), 3),
        total_compression_ratio=round(fp16_tot / max(packed_tot, 1), 3),
        role_bit_summary={
            "boundary": bits_boundary,
            "attn": bits_attn,
            "attn_o": bits_attn_o,
            "ffn_read": bits_ffn_read,
            "ffn_down": bits_ffn_down,
        },
    )

    manifest = {
        "schema": PACKED_MODEL_SCHEMA,
        "weights_file": weights_path.name,
        "weights_sha256": sha256,
        "weights_bytes": weights_path.stat().st_size,
        "packed_modules": packed_modules_map,
        "tied_weights": tied_weights,
        "attn_overrides": {},
        "quant_report": qrep.to_dict(),
        "metadata": {"source": str(model_id_or_dir), "preset": preset},
    }
    (out / "clr_pack_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return out, sha256, manifest
