"""Exact U(1)^{d_h/2} Rotary Position Embedding (RoPE) transport utilities.

Implements forward RoPE ``R(pos)``, exact inverse content-frame transport ``R(-pos)``,
and analytical UV/IR frequency splitting (Gates 11A-v2, 15, 16A, 17D; Lean Module 20 & 22).
"""

from __future__ import annotations

import math

import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard HuggingFace half-split RoPE 90-degree rotation."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation ``R(pos) x`` (supports full or partial rotary dim)."""
    rot_dim = cos.shape[-1]
    if rot_dim == x.shape[-1]:
        return (x * cos) + (rotate_half(x) * sin)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    y_rot = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((y_rot, x_pass), dim=-1)


def invert_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse RoPE ``R(-pos) x`` recovering content-frame keys without hooks."""
    return apply_rope(x, cos, -sin)


def rope_cos_sin(
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(cos, sin)`` tables for arbitrary (possibly fractional) positions.

    Always returns tables of last dimension ``rotary_dim = 2 * inv_freq.numel()`` so
    that ``apply_rope`` / ``invert_rope`` rotate only the rotary coordinates and leave
    any trailing NoPE dimensions untouched on partial-RoPE models (e.g., Gemma 4, Phi, MLA).
    """
    _ = head_dim  # retained for signature compatibility; apply_rope handles partial rotary dims
    pos = positions.to(device=inv_freq.device, dtype=torch.float32)
    freqs = pos.unsqueeze(-1) * inv_freq.float()
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def slow_clamp_rope_cos_sin(
    inv_freq: torch.Tensor,
    positions: torch.Tensor,
    *,
    native_max_pos: int,
    phi_max: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming C1-smooth bounded-phase ``(cos, sin)`` preventing slow-plane cosine sign inversion.

    Fast/medium planes (``inv_freq * native_max_pos >= pi / 2``) keep exact raw positions ``p``.
    Slow planes that never completed a quarter-turn during pretraining (``inv_freq * native_max_pos < pi / 2``)
    preserve exact identity on ``p <= L_0 = 0.5 * native_max_pos`` and smoothly saturate via
    ``p_eff(p) = L_0 + R_m * tanh((p - L_0) / R_m)``. For practical native lengths (where
    ``cap / inv_freq[m] - L_0 >= 1``), relative phase stays bounded by
    ``inv_freq[m] * (p_eff(p_q) - p_eff(p_k)) <= cap`` (up to float32 roundoff, with ``cap <= 1.50 < pi / 2``)
    for all ``0 <= p_k <= p_q`` (keeping ``cos(Delta_phi) > 0`` with zero cached-key re-rotation).
    """
    inv_f = inv_freq.float()
    pos = positions.to(device=inv_f.device, dtype=torch.float32)
    L_nat = float(max(2, int(native_max_pos)))
    L_0 = 0.5 * L_nat
    cap = float(min(max(phi_max, 0.85), 1.50))
    slow_mask = (inv_f * L_nat) < (math.pi * 0.5)

    p_exp = pos.unsqueeze(-1)
    if bool(slow_mask.any()):
        r_m = ((cap / inv_f.clamp_min(1e-12)) - L_0).clamp_min(1.0)
        excess = (p_exp - L_0).clamp_min(0.0)
        p_clamped = L_0 + r_m * torch.tanh(excess / r_m)
        p_eff = torch.where(slow_mask & (p_exp > L_0), p_clamped, p_exp)
    else:
        p_eff = p_exp
    freqs = p_eff * inv_f
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()
