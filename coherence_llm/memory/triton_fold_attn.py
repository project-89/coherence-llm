"""Fused Triton CUDA Gather + Bit-Packed 3-Bit KIVI Dequant + Gap-Free RoPE Re-Basing Attention Kernel.

Eliminates materialization of ``[B, n_kv, L_q, U, d_h]`` gathered K/V and re-based RoPE tensors
in GPU HBM by streaming selected bit-packed 3-bit cold tokens directly into SRAM registers,
applying optional gap-free RoPE rotation in registers, computing GQA attention with FP16 TensorCores
and FP32 online softmax, and returning only ``(out_unf, lse_unf)`` for exact log-sum-exp merge
with local ``[sink | window | chunk]`` attention.

Supports both standard lab-frame unfolding (``rebase=False``) and Gate 17D content-frame position
re-basing (``rebase=True``), both ``halo=0`` and ``halo>0`` deduplicated token lists, and any
GQA group ratio ``n_groups >= 1`` on Turing (sm_75, Tesla T4) through Blackwell (sm_120).
Gracefully returns ``None`` on CPU/MPS or when Triton is not installed.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from coherence_llm.memory.quant import PackedKIVIArena

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fold_kivi3_unfolded_attn_kernel(
        Q_ptr,            # [B, n_kv, L_q, n_groups, D_H] fp16/bf16
        KP_ptr,           # [cap, B, n_kv, n_g, g_eff, D_PACKED] uint8
        KM_ptr,           # [cap, B, n_kv, n_g, 1, D_H] fp16
        KS_ptr,           # [cap, B, n_kv, n_g, 1, D_H] fp16
        VP_ptr,           # [cap, B, n_kv, n_tok, D_PACKED] uint8
        VM_ptr,           # [cap, B, n_kv, n_tok, 1] fp16
        VS_ptr,           # [cap, B, n_kv, n_tok, 1] fp16
        BLK_ptr,          # [B, n_kv, L_q, U] int32
        INB_ptr,          # [B, n_kv, L_q, U] int32
        KEEP_ptr,         # [B, n_kv, L_q, U] uint8
        POSU_ptr,         # [B, n_kv, L_q, U] int32 (unused when REBASE=False)
        COS_ptr,          # [M_tbl, D_H] fp32 (unused when REBASE=False)
        SIN_ptr,          # [M_tbl, D_H] fp32 (unused when REBASE=False)
        OUT_ptr,          # [B, n_kv, L_q, n_groups, D_H] fp32
        LSE_ptr,          # [B, n_kv, L_q, n_groups] fp32
        # Strides for Q
        sq_b, sq_h, sq_l, sq_g, sq_d,
        # Strides for KP [cap, B, n_kv, n_g, g_eff, D_PACKED]
        skp_blk, skp_b, skp_h, skp_ng, skp_t, skp_d,
        # Strides for KM/KS [cap, B, n_kv, n_g, 1, D_H]
        skm_blk, skm_b, skm_h, skm_ng, skm_d,
        # Strides for VP [cap, B, n_kv, n_tok, D_PACKED]
        svp_blk, svp_b, svp_h, svp_t, svp_d,
        # Strides for VM/VS [cap, B, n_kv, n_tok, 1]
        svm_blk, svm_b, svm_h, svm_t,
        # Strides for BLK/INB/KEEP/POSU [B, n_kv, L_q, U]
        si_b, si_h, si_l, si_u,
        # Strides for COS/SIN [M_tbl, D_H]
        sc_m, sc_d,
        # Strides for OUT [B, n_kv, L_q, n_groups, D_H] and LSE [B, n_kv, L_q, n_groups]
        so_b, so_h, so_l, so_g, so_d,
        sl_b, sl_h, sl_l, sl_g,
        # Runtime dimensions
        n_kv,
        n_groups,
        U_len,
        g_eff,
        scaling,
        # Compile-time constants
        HALF_D: tl.constexpr,
        D_PACKED: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_U: tl.constexpr,
        REBASE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_l = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // n_kv
        h_idx = pid_bh % n_kv

        offs_g = tl.arange(0, BLOCK_G)
        offs_h = tl.arange(0, HALF_D)
        g_mask = offs_g < n_groups

        # Load Q lower/upper halves [BLOCK_G, HALF_D] once into SRAM registers
        q_base = Q_ptr + b_idx * sq_b + h_idx * sq_h + pid_l * sq_l
        q_lo = tl.load(
            q_base + offs_g[:, None] * sq_g + offs_h[None, :] * sq_d,
            mask=g_mask[:, None],
            other=0.0,
        ).to(tl.float16)
        q_hi = tl.load(
            q_base + offs_g[:, None] * sq_g + (offs_h[None, :] + HALF_D) * sq_d,
            mask=g_mask[:, None],
            other=0.0,
        ).to(tl.float16)

        # Precompute 3-bit byte indices and bit shifts for lower/upper head-dim halves
        d_lo = offs_h
        d_hi = offs_h + HALF_D
        bo_lo = (d_lo // 8) * 3 + ((d_lo % 8) * 3) // 8
        sh_lo = ((d_lo % 8) * 3) % 8
        bo_lo_hi = tl.minimum(bo_lo + 1, D_PACKED - 1)

        bo_hi = (d_hi // 8) * 3 + ((d_hi % 8) * 3) // 8
        sh_hi = ((d_hi % 8) * 3) % 8
        bo_hi_hi = tl.minimum(bo_hi + 1, D_PACKED - 1)

        idx_base = b_idx * si_b + h_idx * si_h + pid_l * si_l
        kp_bh = b_idx * skp_b + h_idx * skp_h
        km_bh = b_idx * skm_b + h_idx * skm_h
        vp_bh = b_idx * svp_b + h_idx * svp_h
        vm_bh = b_idx * svm_b + h_idx * svm_h

        # Exact FP32 online softmax state
        m_i = tl.full([BLOCK_G], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc_lo = tl.zeros([BLOCK_G, HALF_D], dtype=tl.float32)
        acc_hi = tl.zeros([BLOCK_G, HALF_D], dtype=tl.float32)

        offs_u_base = tl.arange(0, BLOCK_U)
        for u0 in range(0, U_len, BLOCK_U):
            u_idx = u0 + offs_u_base
            u_in = u_idx < U_len
            u_off = idx_base + u_idx * si_u
            keep_u = tl.load(KEEP_ptr + u_off, mask=u_in, other=0)
            valid_u = u_in & (keep_u != 0)

            # Skip completely masked halo-duplicate tiles
            if tl.sum(valid_u.to(tl.int32), axis=0) > 0:
                blk_id = tl.load(BLK_ptr + u_off, mask=valid_u, other=0).to(tl.int64)
                in_b = tl.load(INB_ptr + u_off, mask=valid_u, other=0).to(tl.int64)
                g_id = in_b // g_eff
                t_in_g = in_b % g_eff

                # Unpack 3-bit K directly in registers
                k_row = kp_bh + blk_id * skp_blk + g_id * skp_ng + t_in_g * skp_t
                kb0_lo = tl.load(KP_ptr + k_row[:, None] + bo_lo[None, :] * skp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                kb1_lo = tl.load(KP_ptr + k_row[:, None] + bo_lo_hi[None, :] * skp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                kq_lo = ((kb0_lo | (kb1_lo << 8)) >> sh_lo[None, :]) & 7

                kb0_hi = tl.load(KP_ptr + k_row[:, None] + bo_hi[None, :] * skp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                kb1_hi = tl.load(KP_ptr + k_row[:, None] + bo_hi_hi[None, :] * skp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                kq_hi = ((kb0_hi | (kb1_hi << 8)) >> sh_hi[None, :]) & 7

                km_row = km_bh + blk_id * skm_blk + g_id * skm_ng
                kmin_lo = tl.load(KM_ptr + km_row[:, None] + d_lo[None, :] * skm_d, mask=valid_u[:, None], other=0.0).to(tl.float32)
                ksc_lo = tl.load(KS_ptr + km_row[:, None] + d_lo[None, :] * skm_d, mask=valid_u[:, None], other=0.0).to(tl.float32)
                kmin_hi = tl.load(KM_ptr + km_row[:, None] + d_hi[None, :] * skm_d, mask=valid_u[:, None], other=0.0).to(tl.float32)
                ksc_hi = tl.load(KS_ptr + km_row[:, None] + d_hi[None, :] * skm_d, mask=valid_u[:, None], other=0.0).to(tl.float32)

                k_lo = kq_lo.to(tl.float32) * ksc_lo + kmin_lo
                k_hi = kq_hi.to(tl.float32) * ksc_hi + kmin_hi

                # Optional in-register Gate 17D gap-free RoPE position re-basing
                if REBASE:
                    pos_u = tl.load(POSU_ptr + u_off, mask=valid_u, other=0).to(tl.int64)
                    c_h = tl.load(COS_ptr + pos_u[:, None] * sc_m + d_lo[None, :] * sc_d, mask=valid_u[:, None], other=1.0).to(tl.float32)
                    s_h = tl.load(SIN_ptr + pos_u[:, None] * sc_m + d_lo[None, :] * sc_d, mask=valid_u[:, None], other=0.0).to(tl.float32)
                    k_re_lo = k_lo * c_h - k_hi * s_h
                    k_re_hi = k_hi * c_h + k_lo * s_h
                    k_lo = k_re_lo
                    k_hi = k_re_hi

                # QK^T via FP16 TensorCores -> FP32 scores [BLOCK_G, BLOCK_U]
                scores = (
                    tl.dot(q_lo, tl.trans(k_lo.to(tl.float16)))
                    + tl.dot(q_hi, tl.trans(k_hi.to(tl.float16)))
                ) * scaling
                scores = tl.where(valid_u[None, :], scores, -1e38)

                # Online softmax update
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
                p = tl.where(valid_u[None, :], tl.exp(scores - m_new[:, None]), 0.0)
                l_new = alpha * l_i + tl.sum(p, axis=1)

                # Unpack 3-bit V directly in registers
                v_row = vp_bh + blk_id * svp_blk + in_b * svp_t
                vb0_lo = tl.load(VP_ptr + v_row[:, None] + bo_lo[None, :] * svp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                vb1_lo = tl.load(VP_ptr + v_row[:, None] + bo_lo_hi[None, :] * svp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                vq_lo = ((vb0_lo | (vb1_lo << 8)) >> sh_lo[None, :]) & 7

                vb0_hi = tl.load(VP_ptr + v_row[:, None] + bo_hi[None, :] * svp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                vb1_hi = tl.load(VP_ptr + v_row[:, None] + bo_hi_hi[None, :] * svp_d, mask=valid_u[:, None], other=0).to(tl.uint32)
                vq_hi = ((vb0_hi | (vb1_hi << 8)) >> sh_hi[None, :]) & 7

                vm_off = vm_bh + blk_id * svm_blk + in_b * svm_t
                vmin_u = tl.load(VM_ptr + vm_off, mask=valid_u, other=0.0).to(tl.float32)[:, None]
                vsc_u = tl.load(VS_ptr + vm_off, mask=valid_u, other=0.0).to(tl.float32)[:, None]

                v_lo = vq_lo.to(tl.float32) * vsc_u + vmin_u
                v_hi = vq_hi.to(tl.float32) * vsc_u + vmin_u

                p_fp16 = p.to(tl.float16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_fp16, v_lo.to(tl.float16))
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_fp16, v_hi.to(tl.float16))
                m_i = m_new
                l_i = l_new

        has_any = l_i > 0.0
        inv_l = tl.where(has_any, 1.0 / l_i, 0.0)
        out_lo = acc_lo * inv_l[:, None]
        out_hi = acc_hi * inv_l[:, None]
        lse = tl.where(has_any, m_i + tl.log(tl.where(has_any, l_i, 1.0)), -1e38)

        out_base = OUT_ptr + b_idx * so_b + h_idx * so_h + pid_l * so_l
        tl.store(out_base + offs_g[:, None] * so_g + d_lo[None, :] * so_d, out_lo, mask=g_mask[:, None])
        tl.store(out_base + offs_g[:, None] * so_g + d_hi[None, :] * so_d, out_hi, mask=g_mask[:, None])
        lse_base = LSE_ptr + b_idx * sl_b + h_idx * sl_h + pid_l * sl_l
        tl.store(lse_base + offs_g * sl_g, lse, mask=g_mask)


def can_use_triton_fold_kivi3(
    arena: "PackedKIVIArena",
    q_device: torch.device,
    d_h: int,
    rot_d: int | None = None,
    rebase: bool = False,
) -> bool:
    """Check whether the fused Triton CUDA kernel is eligible for this layer & call."""
    if not HAS_TRITON or os.environ.get("COHERENCE_DISABLE_TRITON_FOLD", "0") == "1":
        return False
    if q_device.type != "cuda":
        return False
    if arena.count == 0 or arena.n_bits != 3 or not arena.bit_packed:
        return False
    if getattr(arena, "codec", "kivi") != "kivi" or arena.k_min is None or arena.v_min is None:
        return False
    if arena.k_codes is None or arena.v_codes is None or not arena.k_codes.is_cuda:
        return False
    if arena.v_head_dim != arena.head_dim or arena.v_head_dim != d_h:
        return False
    if int(arena.v_codes.shape[-1]) != int(arena.k_codes.shape[-1]):
        return False
    # Require power-of-two head_dim >= 32 (so HALF_D >= 16 satisfies tl.dot TensorCore min K=16)
    if d_h < 32 or (d_h & (d_h - 1)) != 0 or d_h > 256:
        return False
    if rebase and rot_d is not None and rot_d != d_h:
        return False
    return True


def triton_unfolded_kivi3_attention(
    *,
    q_g: torch.Tensor,          # [B, n_kv, L_q, n_groups, D_H]
    arena: "PackedKIVIArena",
    blk_ids: torch.Tensor,      # [B, n_kv, L_q, U] int32/int64
    in_blk: torch.Tensor,       # [B, n_kv, L_q, U] int32/int64
    keep_mask: torch.Tensor,    # [B, n_kv, L_q, U] bool/uint8
    scaling: float,
    pos_u: torch.Tensor | None = None,      # [B, n_kv, L_q, U] int32/int64
    cos_tbl: torch.Tensor | None = None,    # [M_tbl, D_H] fp32
    sin_tbl: torch.Tensor | None = None,    # [M_tbl, D_H] fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Triton gather + 3-bit KIVI unpack + optional RoPE re-base + online softmax.

    Returns ``(out_unf, lse_unf)`` where ``out_unf`` has shape ``[B, n_kv, L_q, n_groups, D_H]``
    (float32) and ``lse_unf`` has shape ``[B, n_kv, L_q, n_groups]`` (float32).
    """
    assert HAS_TRITON
    assert arena.k_codes is not None and arena.k_min is not None and arena.k_scale is not None
    assert arena.v_codes is not None and arena.v_min is not None and arena.v_scale is not None

    q_c = q_g.to(dtype=torch.float16).contiguous()
    B_batch, n_kv, L_q, n_groups, d_h = q_c.shape
    U_len = int(blk_ids.shape[-1])
    dev = q_c.device

    out_unf = torch.empty((B_batch, n_kv, L_q, n_groups, d_h), dtype=torch.float32, device=dev)
    lse_unf = torch.full((B_batch, n_kv, L_q, n_groups), float("-inf"), dtype=torch.float32, device=dev)
    if U_len == 0:
        return out_unf, lse_unf

    blk_i32 = blk_ids.to(device=dev, dtype=torch.int32).contiguous()
    inb_i32 = in_blk.to(device=dev, dtype=torch.int32).contiguous()
    keep_u8 = keep_mask.to(device=dev, dtype=torch.uint8).contiguous()

    rebase = pos_u is not None and cos_tbl is not None and sin_tbl is not None
    if rebase:
        assert pos_u is not None and cos_tbl is not None and sin_tbl is not None
        posu_i32 = pos_u.to(device=dev, dtype=torch.int32).contiguous()
        cos_c = cos_tbl.to(device=dev, dtype=torch.float32).contiguous()
        sin_c = sin_tbl.to(device=dev, dtype=torch.float32).contiguous()
        sc_m, sc_d = cos_c.stride(0), cos_c.stride(1)
    else:
        posu_i32 = blk_i32
        cos_c = out_unf
        sin_c = out_unf
        sc_m, sc_d = 0, 0

    kp = arena.k_codes
    km = arena.k_min.squeeze(4)      # [cap, B, n_kv, n_g, D_H]
    ks = arena.k_scale.squeeze(4)    # [cap, B, n_kv, n_g, D_H]
    vp = arena.v_codes
    vm = arena.v_min.squeeze(4)      # [cap, B, n_kv, n_tok]
    vs = arena.v_scale.squeeze(4)    # [cap, B, n_kv, n_tok]

    # Pad BLOCK_G to next power of 2 >= 16 (minimum M for tl.dot TensorCores)
    block_g = 16
    while block_g < n_groups:
        block_g *= 2
    block_u = 32
    d_packed = int(kp.shape[-1])
    half_d = d_h // 2

    grid = (B_batch * n_kv, L_q)
    _fold_kivi3_unfolded_attn_kernel[grid](
        q_c, kp, km, ks, vp, vm, vs,
        blk_i32, inb_i32, keep_u8, posu_i32, cos_c, sin_c,
        out_unf, lse_unf,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3), q_c.stride(4),
        kp.stride(0), kp.stride(1), kp.stride(2), kp.stride(3), kp.stride(4), kp.stride(5),
        km.stride(0), km.stride(1), km.stride(2), km.stride(3), km.stride(4),
        vp.stride(0), vp.stride(1), vp.stride(2), vp.stride(3), vp.stride(4),
        vm.stride(0), vm.stride(1), vm.stride(2), vm.stride(3),
        blk_i32.stride(0), blk_i32.stride(1), blk_i32.stride(2), blk_i32.stride(3),
        sc_m, sc_d,
        out_unf.stride(0), out_unf.stride(1), out_unf.stride(2), out_unf.stride(3), out_unf.stride(4),
        lse_unf.stride(0), lse_unf.stride(1), lse_unf.stride(2), lse_unf.stride(3),
        n_kv,
        n_groups,
        U_len,
        int(arena.group_size),
        float(scaling),
        HALF_D=half_d,
        D_PACKED=d_packed,
        BLOCK_G=block_g,
        BLOCK_U=block_u,
        REBASE=rebase,
        num_warps=4,
    )
    # Replace -1e38 sentinel with exact -inf for clean LSE merge
    lse_unf = torch.where(lse_unf <= -1e30, torch.full_like(lse_unf, float("-inf")), lse_unf)
    return out_unf, lse_unf
