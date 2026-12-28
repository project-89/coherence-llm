"""Zero-Backprop GPU-Accelerated Weight Quantization: Stock Uniform INT4 Control & CLR RHT+Lloyd-Max TQ4.

Implements two clean, audited post-training weight quantizers (zero gradient steps, zero neural training):
  1. ``quantize_model_stock_uniform_w4``: Standard uniform symmetric group-wise INT4 baseline
     (fair external control with zero coherence geometry, zero rotation, and zero role protection).
  2. ``quantize_model_clr_tq``: Coherence tensor-role-aware Randomized Walsh-Hadamard Transform (RHT)
     + optimal N(0,1) Lloyd-Max quantization (``TQ4`` / ``TQ3``) guided by audited Lohe relative
     residual kick ``||w_h|| / ||x||``:
       - Boundary layers (first ``boundary_first``, last ``boundary_last``): higher precision (default 8-bit)
       - Residual write-back (``down_proj``) & slow-RoPE IR rows of ``SplitUVFactoredLinear``: protected
         higher precision (default 6-bit) because write-back errors compound through the residual stream
       - Attention (``q/k/v/o``) & FFN read (``gate/up``): RHT + N(0,1) Lloyd-Max 4-bit (or 3-bit on
         lowest-kick interior layers)

Honest accounting:
  Every call returns a ``WeightQuantReport`` reporting BOTH quantized-linear packed bytes and
  whole-model packed bytes (including unquantized FP16 embeddings, ``lm_head``, and layer norms).
  In PyTorch eager execution, weights are quantized and dequantized in-place back to the model's
  compute dtype (FP16/BF16/FP32) for standard cuBLAS GEMM evaluation; ``packed_total_gib`` records
  the exact bit-packed serialized/packed-kernel storage footprint.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import torch
import torch.nn as nn

from coherence_llm.anatomy.scanner import LoheAnatomyReport
from coherence_llm.memory.quant import packed_dim_size, walsh_hadamard_transform
from coherence_llm.model_adapter import get_attention_module, get_transformer_layers
from coherence_llm.optimize.casimir_asvd import FactoredLinear
from coherence_llm.optimize.split_uv import SplitUVFactoredLinear


# Exact optimal Lloyd-Max centroids for N(0, 1) (Turney TQ4_1S 16-level + exact 4- and 8-level solutions)
_WEIGHT_LM_CENTROIDS: dict[int, tuple[float, ...]] = {
    2: (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
    3: (-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457),
    4: (
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
    ),
}


def _packed_bytes_uniform(n_rows: int, n_cols: int, n_bits: int, group_size: int) -> int:
    """Exact bit-packed payload + FP16 per-group absmax scale bytes (unpadded logical columns)."""
    n_groups_per_row = (n_cols + group_size - 1) // group_size
    payload = n_rows * packed_dim_size(n_cols, n_bits)
    scales = n_rows * n_groups_per_row * 2  # 1 FP16 scale per group
    return int(payload + scales)


def _packed_bytes_rht(n_rows: int, n_cols: int, n_bits: int, block_size: int, *, dual_scale: bool) -> int:
    """Exact bit-packed payload + FP16 block scale bytes for RHT quantization (zero rotation storage).

    RHT mixes zero-padded tail entries across the entire last ``block_size`` block, so exact
    inverse reconstruction requires storing all ``padded_cols = n_blocks_per_row * block_size``
    rotated codes per row.
    """
    n_blocks_per_row = (n_cols + block_size - 1) // block_size
    padded_cols = n_blocks_per_row * block_size
    payload = math.ceil((n_rows * padded_cols * n_bits) / 8.0)
    n_scales_per_block = 3 if dual_scale else 1  # 1 RMS/absmax scale (or 1 pre + 2 half-block scales)
    scales = n_rows * n_blocks_per_row * n_scales_per_block * 2
    return int(payload + scales)


def _rht_weight_signs(n_blocks_per_row: int, block_size: int, *, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic +-1 RHT signs generated on CPU for bit-exact cross-device parity."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    s = torch.randint(0, 2, (1, n_blocks_per_row, block_size), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
    return s.to(device=device)


@torch.no_grad()
def quantize_tensor_group_uniform(
    w: torch.Tensor,
    *,
    n_bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Symmetric group-wise uniform quantization along the last dimension; returns ``(w_q, packed_bytes)``."""
    if n_bits >= 16:
        return w.clone(), int(w.numel() * 2)
    if not (2 <= n_bits <= 8):
        raise ValueError(f"n_bits must be in [2, 8] or >= 16, got {n_bits}")
    orig_dtype = w.dtype
    rows, cols = int(w.shape[0]), int(w.shape[1])
    pad = (-cols) % group_size
    wf = w.detach().float()
    if pad > 0:
        wf = torch.cat([wf, torch.zeros((rows, pad), device=wf.device, dtype=torch.float32)], dim=1)
    n_g = wf.shape[1] // group_size
    wg = wf.reshape(rows, n_g, group_size)
    qmax = float((1 << (n_bits - 1)) - 1)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    # Round scale to FP16 to match real packed FP16 scale fidelity!
    scale_f16 = scale.to(torch.float16).float().clamp_min(1e-7)
    wq = torch.round(wg / scale_f16).clamp(-qmax, qmax) * scale_f16
    out = wq.reshape(rows, wf.shape[1])[:, :cols].to(dtype=orig_dtype)
    return out, _packed_bytes_uniform(rows, cols, n_bits, group_size)


@torch.no_grad()
def quantize_tensor_rht_lloyd_max(
    w: torch.Tensor,
    *,
    n_bits: int = 4,
    block_size: int = 64,
    seed: int = 42,
    dual_scale: bool = False,
) -> tuple[torch.Tensor, int]:
    """GPU-vectorized Randomized Walsh-Hadamard Transform + optimal N(0,1) Lloyd-Max quantization.

    For ``n_bits in (2, 3, 4)``, uses exact optimal N(0,1) Lloyd-Max centroids after RHT;
    for ``n_bits in (5, 6, 7, 8)``, uses RHT + symmetric uniform absmax (tight >30 dB SNR).
    Returns ``(w_q, packed_bytes)``.
    """
    if n_bits >= 16:
        return w.clone(), int(w.numel() * 2)
    if not (2 <= n_bits <= 8):
        raise ValueError(f"n_bits must be in [2, 8] or >= 16, got {n_bits}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")

    orig_dtype = w.dtype
    rows, cols = int(w.shape[0]), int(w.shape[1])
    pad = (-cols) % block_size
    wf = w.detach().float()
    if pad > 0:
        wf = torch.cat([wf, torch.zeros((rows, pad), device=wf.device, dtype=torch.float32)], dim=1)
    n_blk = wf.shape[1] // block_size
    wb = wf.reshape(rows, n_blk, block_size)

    signs = _rht_weight_signs(n_blk, block_size, seed=seed, device=wf.device)
    if dual_scale:
        pre_sc = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
        wb_norm = wb / pre_sc
        w_rot = walsh_hadamard_transform(wb_norm * signs)
        half = block_size // 2
        h0, h1 = w_rot[..., :half], w_rot[..., half:]
        if n_bits in _WEIGHT_LM_CENTROIDS:
            cents = torch.tensor(_WEIGHT_LM_CENTROIDS[n_bits], device=wf.device, dtype=torch.float32)
            bounds = 0.5 * (cents[:-1] + cents[1:])
            s0 = h0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
            s1 = h1.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
            q0 = cents[torch.bucketize(h0 / s0, bounds)] * s0
            q1 = cents[torch.bucketize(h1 / s1, bounds)] * s1
        else:
            qmax = float((1 << (n_bits - 1)) - 1)
            s0 = (h0.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax).to(torch.float16).float().clamp_min(1e-7)
            s1 = (h1.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax).to(torch.float16).float().clamp_min(1e-7)
            q0 = torch.round(h0 / s0).clamp(-qmax, qmax) * s0
            q1 = torch.round(h1 / s1).clamp(-qmax, qmax) * s1
        w_q_rot = torch.cat((q0, q1), dim=-1)
        w_rec = (walsh_hadamard_transform(w_q_rot) * signs) * pre_sc
    else:
        w_rot = walsh_hadamard_transform(wb * signs)
        if n_bits in _WEIGHT_LM_CENTROIDS:
            cents = torch.tensor(_WEIGHT_LM_CENTROIDS[n_bits], device=wf.device, dtype=torch.float32)
            bounds = 0.5 * (cents[:-1] + cents[1:])
            rms = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
            w_q_rot = cents[torch.bucketize(w_rot / rms, bounds)] * rms
        else:
            qmax = float((1 << (n_bits - 1)) - 1)
            sc = (w_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax).to(torch.float16).float().clamp_min(1e-7)
            w_q_rot = torch.round(w_rot / sc).clamp(-qmax, qmax) * sc
        w_rec = walsh_hadamard_transform(w_q_rot) * signs

    out = w_rec.reshape(rows, wf.shape[1])[:, :cols].to(dtype=orig_dtype)
    return out, _packed_bytes_rht(rows, cols, n_bits, block_size, dual_scale=dual_scale)


@dataclass
class WeightQuantReport:
    """Honest whole-model vs. quantized-linear weight byte accounting."""

    method: str
    modules_quantized: int
    total_params: int
    quantized_linear_params: int
    unquantized_params: int
    packed_linear_bytes: int
    packed_total_bytes: int
    fp16_linear_mib: float
    packed_linear_mib: float
    fp16_total_mib: float
    packed_total_mib: float
    avg_linear_bits_effective: float
    avg_total_bits_effective: float
    linear_compression_ratio: float
    total_compression_ratio: float
    role_bit_summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_layer_projections(layer: nn.Module) -> list[tuple[str, str, nn.Module]]:
    """Yield ``(role, attr_name, module)`` for attention and MLP projections in one transformer layer."""
    out: list[tuple[str, str, nn.Module]] = []
    attn = get_attention_module(layer)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        m = getattr(attn, name, None)
        if m is not None and isinstance(m, (nn.Linear, SplitUVFactoredLinear, FactoredLinear)):
            role = "attn_o" if name == "o_proj" else "attn_qkv"
            out.append((role, name, m))
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        for name in ("gate_proj", "up_proj", "down_proj"):
            m = getattr(mlp, name, None)
            if m is not None and isinstance(m, (nn.Linear, SplitUVFactoredLinear, FactoredLinear)):
                role = "ffn_down" if name == "down_proj" else "ffn_read"
                out.append((role, name, m))
    return out


def _build_weight_report(
    *,
    method: str,
    model: nn.Module,
    modules_quantized: int,
    quantized_params: int,
    packed_linear_bytes: int,
    role_bit_summary: dict[str, int],
) -> WeightQuantReport:
    total_params = sum(int(p.numel()) for p in model.parameters())
    unquant_params = max(0, total_params - quantized_params)
    fp16_linear_bytes = quantized_params * 2
    fp16_total_bytes = total_params * 2
    packed_total_bytes = packed_linear_bytes + unquant_params * 2
    mib = 1024.0 ** 2
    return WeightQuantReport(
        method=method,
        modules_quantized=modules_quantized,
        total_params=total_params,
        quantized_linear_params=quantized_params,
        unquantized_params=unquant_params,
        packed_linear_bytes=int(packed_linear_bytes),
        packed_total_bytes=int(packed_total_bytes),
        fp16_linear_mib=round(fp16_linear_bytes / mib, 2),
        packed_linear_mib=round(packed_linear_bytes / mib, 2),
        fp16_total_mib=round(fp16_total_bytes / mib, 2),
        packed_total_mib=round(packed_total_bytes / mib, 2),
        avg_linear_bits_effective=round((packed_linear_bytes * 8.0) / max(quantized_params, 1), 3),
        avg_total_bits_effective=round((packed_total_bytes * 8.0) / max(total_params, 1), 3),
        linear_compression_ratio=round(fp16_linear_bytes / max(packed_linear_bytes, 1), 3),
        total_compression_ratio=round(fp16_total_bytes / max(packed_total_bytes, 1), 3),
        role_bit_summary=dict(role_bit_summary),
    )


@torch.no_grad()
def quantize_model_stock_uniform_w4(
    model: nn.Module,
    *,
    n_bits: int = 4,
    group_size: int = 128,
) -> WeightQuantReport:
    """Fair external control: plain uniform symmetric group-wise INT4 across all transformer linears."""
    layers = get_transformer_layers(model)
    mod_cnt = 0
    q_params = 0
    packed_bytes = 0

    for layer in layers:
        for _role, _name, mod in _iter_layer_projections(layer):
            if isinstance(mod, nn.Linear):
                wq, pb = quantize_tensor_group_uniform(mod.weight.data, n_bits=n_bits, group_size=group_size)
                mod.weight.data.copy_(wq)
                q_params += int(mod.weight.numel())
                packed_bytes += pb
                mod_cnt += 1
            elif isinstance(mod, SplitUVFactoredLinear):
                for p in (mod.ir_weight, mod.uv_down, mod.uv_up):
                    wq, pb = quantize_tensor_group_uniform(p.data, n_bits=n_bits, group_size=group_size)
                    p.data.copy_(wq)
                    q_params += int(p.numel())
                    packed_bytes += pb
                mod_cnt += 1
            elif isinstance(mod, FactoredLinear):
                for p in (mod.down, mod.up):
                    wq, pb = quantize_tensor_group_uniform(p.data, n_bits=n_bits, group_size=group_size)
                    p.data.copy_(wq)
                    q_params += int(p.numel())
                    packed_bytes += pb
                mod_cnt += 1

    return _build_weight_report(
        method=f"stock_uniform_w{n_bits}_g{group_size}",
        model=model,
        modules_quantized=mod_cnt,
        quantized_params=q_params,
        packed_linear_bytes=packed_bytes,
        role_bit_summary={"all_transformer_linears": n_bits},
    )


@torch.no_grad()
def quantize_model_clr_tq(
    model: nn.Module,
    anatomy_report: LoheAnatomyReport | None = None,
    *,
    bits_attn: int = 4,
    bits_attn_o: int | None = None,
    bits_ffn_read: int = 4,
    bits_ffn_down: int = 6,
    bits_boundary: int = 8,
    bits_low_kick: int | None = None,
    low_kick_frac: float = 0.25,
    boundary_first: int = 2,
    boundary_last: int = 2,
    block_size: int = 64,
    dual_scale: bool = False,
    seed: int = 42,
) -> WeightQuantReport:
    """Coherence tensor-role-aware RHT + Lloyd-Max weight quantization guided by Lohe Anatomy.

    Protects boundary layers (first ``boundary_first``, last ``boundary_last``), residual write-back
    (``down_proj`` and optionally ``o_proj`` via ``bits_attn_o``), and slow-RoPE IR rows of
    ``SplitUVFactoredLinear``, while applying RHT + N(0,1) Lloyd-Max quantization to attention and
    FFN-read projections. Optionally assigns ``bits_low_kick`` (e.g. 3-bit) to interior FFN-read
    projections in the lowest Lohe relative-kick layers.
    """
    layers = get_transformer_layers(model)
    n_layers = len(layers)
    boundary_set = set(range(min(boundary_first, n_layers))) | set(range(max(0, n_layers - boundary_last), n_layers))
    eff_bits_attn_o = bits_attn if bits_attn_o is None else int(bits_attn_o)

    low_kick_layers: set[int] = set()
    if bits_low_kick is not None and anatomy_report is not None:
        kicks = anatomy_report.head_matrix("rel_write_norm")  # [L, n_q]
        layer_score = [(float(kicks[li].median().item()), li) for li in range(n_layers) if li not in boundary_set]
        layer_score.sort(key=lambda t: (t[0], t[1]))
        n_low = max(1, int(round(len(layer_score) * max(0.0, min(1.0, low_kick_frac)))))
        low_kick_layers = {li for _, li in layer_score[:n_low]}

    mod_cnt = 0
    q_params = 0
    packed_bytes = 0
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
                    wq, pb = quantize_tensor_group_uniform(mod.weight.data, n_bits=nb, group_size=128)
                else:
                    wq, pb = quantize_tensor_rht_lloyd_max(
                        mod.weight.data, n_bits=nb, block_size=block_size, seed=s_mod, dual_scale=dual_scale
                    )
                mod.weight.data.copy_(wq)
                q_params += int(mod.weight.numel())
                packed_bytes += pb
                mod_cnt += 1
            elif isinstance(mod, SplitUVFactoredLinear):
                # Keep slow-band IR content rows protected (min 6-bit, or boundary bits); quantize UV factors smoothly!
                nb_ir = max(nb, min(6, bits_boundary))
                wq_ir, pb_ir = (
                    quantize_tensor_group_uniform(mod.ir_weight.data, n_bits=nb_ir, group_size=128)
                    if nb_ir >= 8
                    else quantize_tensor_rht_lloyd_max(
                        mod.ir_weight.data, n_bits=nb_ir, block_size=block_size, seed=s_mod, dual_scale=dual_scale
                    )
                )
                mod.ir_weight.data.copy_(wq_ir)
                q_params += int(mod.ir_weight.numel())
                packed_bytes += pb_ir
                # Balanced SVD factors use per-group uniform absmax (no Gaussian assumption on singular factors)
                for p in (mod.uv_down, mod.uv_up):
                    wq_uv, pb_uv = quantize_tensor_group_uniform(p.data, n_bits=nb, group_size=64)
                    p.data.copy_(wq_uv)
                    q_params += int(p.numel())
                    packed_bytes += pb_uv
                mod_cnt += 1
            elif isinstance(mod, FactoredLinear):
                for p in (mod.down, mod.up):
                    wq_f, pb_f = quantize_tensor_group_uniform(p.data, n_bits=nb, group_size=64)
                    p.data.copy_(wq_f)
                    q_params += int(p.numel())
                    packed_bytes += pb_f
                mod_cnt += 1

    tag = f"clr_tq_a{bits_attn}_r{bits_ffn_read}_d{bits_ffn_down}_b{bits_boundary}"
    if bits_low_kick is not None:
        tag += f"_lk{bits_low_kick}"
    return _build_weight_report(
        method=tag,
        model=model,
        modules_quantized=mod_cnt,
        quantized_params=q_params,
        packed_linear_bytes=packed_bytes,
        role_bit_summary=role_bits_used,
    )
