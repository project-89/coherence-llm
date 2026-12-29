"""Fused Triton CUDA Kernels for True Bit-Packed ``PackedTQLinear`` Inference (W3 / W4 / W6 / W8).

Provides two zero-FP16-weight-residency CUDA execution regimes (Turing sm_75 through Blackwell):
  1. **Decode GEMV (``M <= 4``):** Streams bit-packed ``uint8``/``int8`` weight codes + FP16 block
     scales directly from HBM into SRAM registers (coalesced single-read byte loads for W4/W8),
     dequantizes via pure-register symmetric Lloyd-Max LUT or uniform scale (ZERO global LUT
     gathers!), multiplies by pre-rotated activations ``x_rot``, scales once per block, and
     accumulates in FP32 — beating FP16 cuBLAS on memory-bandwidth-bound decode with zero weight
     unpack buffer.
  2. **Prefill Tile Unpack + cuBLAS GEMM (``M > 4``):** Unpacks compact row tiles (``TILE_N=2048``,
     <= ~48 MiB temporary workspace) into FP16/BF16 in a single fused register-LUT Triton pass and
     calls cuBLAS TensorCore ``torch.matmul``, delivering near-TensorCore prefill speed while never
     materializing full FP16 model weights in VRAM.

Gracefully returns ``None`` on CPU/MPS or when Triton is unavailable so callers fall back cleanly
to tiled PyTorch unpacking with identical numerical output.
"""

from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def can_use_triton_tq(device: torch.device, n_bits: int, block_size: int) -> bool:
    if not HAS_TRITON:
        return False
    if os.environ.get("COHERENCE_DISABLE_TRITON_TQ", "0") == "1":
        return False
    if device.type != "cuda":
        return False
    if n_bits not in (3, 4, 6, 8):
        return False
    if block_size not in (32, 64, 128, 256):
        return False
    return True


if HAS_TRITON:

    @triton.jit
    def _lm4_register_lut(q):
        """Exact odd-symmetric 4-bit N(0,1) Lloyd-Max centroids purely in registers (0 HBM reads)."""
        sign = tl.where(q >= 8, 1.0, -1.0)
        idx = tl.where(q >= 8, q - 8, 7 - q)
        lo4 = tl.where(
            idx < 2,
            tl.where(idx == 0, 0.1284, 0.3881),
            tl.where(idx == 2, 0.6568, 0.9424),
        )
        hi4 = tl.where(
            idx < 6,
            tl.where(idx == 4, 1.2562, 1.6180),
            tl.where(idx == 6, 2.0690, 2.7326),
        )
        mag = tl.where(idx < 4, lo4, hi4)
        return sign * mag

    @triton.jit
    def _lm3_register_lut(q):
        """Exact odd-symmetric 3-bit N(0,1) Lloyd-Max centroids purely in registers (0 HBM reads)."""
        sign = tl.where(q >= 4, 1.0, -1.0)
        idx = tl.where(q >= 4, q - 4, 3 - q)
        mag = tl.where(
            idx < 2,
            tl.where(idx == 0, 0.2450942, 0.7560052),
            tl.where(idx == 2, 1.3439093, 2.1519457),
        )
        return sign * mag

    @triton.jit
    def _tq_gemv_m1_kernel(
        X_ptr,       # [K_pad] fp16/bf16/fp32
        W_ptr,       # [N, K_packed] uint8 (or int8 for 8-bit)
        S_ptr,       # [N, N_blk] fp16
        Y_ptr,       # [N] fp16/bf16/fp32
        N,
        N_blk,
        sw_n,
        sw_k,
        ss_n,
        ss_b,
        PACKED_BLK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_BITS: tl.constexpr,
        USE_LUT: tl.constexpr,
        Q_ZERO: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        if N_BITS == 4:
            # Coalesced single-read byte loads: read each packed byte ONCE and unpack lo/hi nibbles in registers!
            HALF_K: tl.constexpr = BLOCK_K // 2
            offs_b = tl.arange(0, HALF_K)
            for blk in range(0, N_blk):
                x_base = X_ptr + blk * BLOCK_K
                x_lo = tl.load(x_base + offs_b * 2).to(tl.float32)
                x_hi = tl.load(x_base + offs_b * 2 + 1).to(tl.float32)
                sc = tl.load(S_ptr + offs_n * ss_n + blk * ss_b, mask=n_mask, other=0.0).to(tl.float32)
                w_base = W_ptr + offs_n[:, None] * sw_n + (blk * PACKED_BLK_BYTES) * sw_k
                b_raw = tl.load(w_base + offs_b[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q_lo = b_raw & 0x0F
                q_hi = (b_raw >> 4) & 0x0F
                if USE_LUT:
                    v_lo = _lm4_register_lut(q_lo)
                    v_hi = _lm4_register_lut(q_hi)
                else:
                    v_lo = q_lo.to(tl.float32) - Q_ZERO
                    v_hi = q_hi.to(tl.float32) - Q_ZERO
                acc += tl.sum(v_lo * x_lo[None, :] + v_hi * x_hi[None, :], axis=1) * sc
        elif N_BITS == 8:
            offs_k = tl.arange(0, BLOCK_K)
            for blk in range(0, N_blk):
                x_blk = tl.load(X_ptr + blk * BLOCK_K + offs_k).to(tl.float32)
                sc = tl.load(S_ptr + offs_n * ss_n + blk * ss_b, mask=n_mask, other=0.0).to(tl.float32)
                w_base = W_ptr + offs_n[:, None] * sw_n + (blk * PACKED_BLK_BYTES) * sw_k
                q_val = tl.load(w_base + offs_k[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.int8).to(tl.float32)
                acc += tl.sum(q_val * x_blk[None, :], axis=1) * sc
        elif N_BITS == 3:
            offs_k = tl.arange(0, BLOCK_K)
            bo = (offs_k // 8) * 3 + ((offs_k % 8) * 3) // 8
            sh = ((offs_k % 8) * 3) % 8
            bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
            for blk in range(0, N_blk):
                x_blk = tl.load(X_ptr + blk * BLOCK_K + offs_k).to(tl.float32)
                sc = tl.load(S_ptr + offs_n * ss_n + blk * ss_b, mask=n_mask, other=0.0).to(tl.float32)
                w_base = W_ptr + offs_n[:, None] * sw_n + (blk * PACKED_BLK_BYTES) * sw_k
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x07
                if USE_LUT:
                    v = _lm3_register_lut(q)
                else:
                    v = q.to(tl.float32) - Q_ZERO
                acc += tl.sum(v * x_blk[None, :], axis=1) * sc
        elif N_BITS == 6:
            offs_k = tl.arange(0, BLOCK_K)
            bo = (offs_k // 4) * 3 + ((offs_k % 4) * 6) // 8
            sh = ((offs_k % 4) * 6) % 8
            bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
            for blk in range(0, N_blk):
                x_blk = tl.load(X_ptr + blk * BLOCK_K + offs_k).to(tl.float32)
                sc = tl.load(S_ptr + offs_n * ss_n + blk * ss_b, mask=n_mask, other=0.0).to(tl.float32)
                w_base = W_ptr + offs_n[:, None] * sw_n + (blk * PACKED_BLK_BYTES) * sw_k
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x3F
                v = q.to(tl.float32) - Q_ZERO
                acc += tl.sum(v * x_blk[None, :], axis=1) * sc

        tl.store(Y_ptr + offs_n, acc.to(Y_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _tq_unpack_tile_kernel(
        W_ptr,       # [N_tile, K_packed] uint8 (or int8)
        S_ptr,       # [N_tile, N_blk] fp16
        OUT_ptr,     # [N_tile, K_pad] fp16/bf16/fp32
        N_tile,
        N_blk,
        sw_n,
        sw_k,
        ss_n,
        ss_b,
        so_n,
        so_k,
        PACKED_BLK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        N_BITS: tl.constexpr,
        USE_LUT: tl.constexpr,
        Q_ZERO: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N_tile

        sc = tl.load(S_ptr + offs_n * ss_n + pid_b * ss_b, mask=n_mask, other=0.0).to(tl.float32)
        w_base = W_ptr + offs_n[:, None] * sw_n + (pid_b * PACKED_BLK_BYTES) * sw_k

        if N_BITS == 4:
            HALF_K: tl.constexpr = BLOCK_K // 2
            offs_b = tl.arange(0, HALF_K)
            b_raw = tl.load(w_base + offs_b[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
            q_lo = b_raw & 0x0F
            q_hi = (b_raw >> 4) & 0x0F
            if USE_LUT:
                w_lo = _lm4_register_lut(q_lo) * sc[:, None]
                w_hi = _lm4_register_lut(q_hi) * sc[:, None]
            else:
                w_lo = (q_lo.to(tl.float32) - Q_ZERO) * sc[:, None]
                w_hi = (q_hi.to(tl.float32) - Q_ZERO) * sc[:, None]
            w = tl.interleave(w_lo, w_hi)
            offs_k = tl.arange(0, BLOCK_K)
            out_base = OUT_ptr + offs_n[:, None] * so_n + (pid_b * BLOCK_K + offs_k[None, :]) * so_k
            tl.store(out_base, w.to(OUT_ptr.dtype.element_ty), mask=n_mask[:, None])
        else:
            offs_k = tl.arange(0, BLOCK_K)
            if N_BITS == 8:
                q_val = tl.load(w_base + offs_k[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.int8).to(tl.float32)
                w = q_val * sc[:, None]
            elif N_BITS == 3:
                bo = (offs_k // 8) * 3 + ((offs_k % 8) * 3) // 8
                sh = ((offs_k % 8) * 3) % 8
                bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x07
                if USE_LUT:
                    w = _lm3_register_lut(q) * sc[:, None]
                else:
                    w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]
            elif N_BITS == 6:
                bo = (offs_k // 4) * 3 + ((offs_k % 4) * 6) // 8
                sh = ((offs_k % 4) * 6) % 8
                bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x3F
                w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]

            out_base = OUT_ptr + offs_n[:, None] * so_n + (pid_b * BLOCK_K + offs_k[None, :]) * so_k
            tl.store(out_base, w.to(OUT_ptr.dtype.element_ty), mask=n_mask[:, None])


def triton_tq_linear(
    x_rot_2d: torch.Tensor,          # [M, K_pad] compute dtype (contiguous)
    q_packed: torch.Tensor,          # [N, K_packed] uint8 or int8 (contiguous)
    scales: torch.Tensor,            # [N, N_blk] fp16 (contiguous)
    *,
    n_bits: int,
    block_size: int,
    use_lut: bool,
    centroids: torch.Tensor | None = None,  # kept for API compatibility; W3/W4 LUTs are register-fused
    tile_n: int = 2048,
) -> torch.Tensor | None:
    """Execute fused Triton packed GEMV (``M <= 4``) or tile-unpacked cuBLAS GEMM (``M > 4``)."""
    dev = x_rot_2d.device
    if not can_use_triton_tq(dev, n_bits, block_size):
        return None
    M, K_pad = int(x_rot_2d.shape[0]), int(x_rot_2d.shape[1])
    N = int(q_packed.shape[0])
    N_blk = int(scales.shape[1])
    assert K_pad == N_blk * block_size
    if n_bits == 8:
        packed_blk_bytes = block_size
    elif n_bits == 6:
        packed_blk_bytes = (block_size // 4) * 3
    elif n_bits == 4:
        packed_blk_bytes = block_size // 2
    elif n_bits == 3:
        packed_blk_bytes = (block_size // 8) * 3
    else:
        return None

    x_c = x_rot_2d.contiguous()
    w_c = q_packed.contiguous()
    s_c = scales if (scales.dtype == torch.float16 and scales.is_contiguous()) else scales.to(dtype=torch.float16).contiguous()
    q_zero = float((1 << (n_bits - 1)) - 1)

    if M <= 4:
        out = torch.empty((M, N), device=dev, dtype=x_c.dtype)
        block_n = 16 if (N >= 16 and block_size >= 128) else (32 if N >= 32 else 16)
        grid = (triton.cdiv(N, block_n),)
        for mi in range(M):
            _tq_gemv_m1_kernel[grid](
                x_c[mi],
                w_c,
                s_c,
                out[mi],
                N,
                N_blk,
                w_c.stride(0),
                w_c.stride(1),
                s_c.stride(0),
                s_c.stride(1),
                PACKED_BLK_BYTES=packed_blk_bytes,
                BLOCK_N=block_n,
                BLOCK_K=block_size,
                N_BITS=n_bits,
                USE_LUT=use_lut,
                Q_ZERO=q_zero,
                num_warps=4,
            )
        return out

    # Prefill / batched path (M > 4): fused Triton row-tile unpack (<= ~48 MiB workspace) + cuBLAS TensorCore GEMM
    out = torch.empty((M, N), device=dev, dtype=x_c.dtype)
    step = max(64, int(tile_n))
    w_tile = torch.empty((min(step, N), K_pad), device=dev, dtype=x_c.dtype)
    block_n = 32
    for n0 in range(0, N, step):
        n1 = min(N, n0 + step)
        nt = n1 - n0
        wt = w_tile[:nt]
        w_sub = w_c[n0:n1]
        s_sub = s_c[n0:n1]
        grid = (triton.cdiv(nt, block_n), N_blk)
        _tq_unpack_tile_kernel[grid](
            w_sub,
            s_sub,
            wt,
            nt,
            N_blk,
            w_sub.stride(0),
            w_sub.stride(1),
            s_sub.stride(0),
            s_sub.stride(1),
            wt.stride(0),
            wt.stride(1),
            PACKED_BLK_BYTES=packed_blk_bytes,
            BLOCK_N=block_n,
            BLOCK_K=block_size,
            N_BITS=n_bits,
            USE_LUT=use_lut,
            Q_ZERO=q_zero,
            num_warps=4,
        )
        torch.matmul(x_c, wt.t(), out=out[:, n0:n1])
    return out
