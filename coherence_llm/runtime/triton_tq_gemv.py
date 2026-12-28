"""Fused Triton CUDA Kernels for True Bit-Packed ``PackedTQLinear`` Inference (W3 / W4 / W6 / W8).

Provides two zero-FP16-weight-residency CUDA execution regimes (Turing sm_75 through Blackwell):
  1. **Decode GEMV (``M <= 4``):** Streams bit-packed ``uint8``/``int8`` weight codes + FP16 block
     scales directly from HBM into SRAM registers, dequantizes via Lloyd-Max centroid LUT or
     symmetric uniform scale in registers, multiplies by pre-rotated activations ``x_rot``, and
     accumulates in FP32 — cutting HBM weight traffic by 2.5x–4.9x with zero weight unpack buffer.
  2. **Prefill Tile Unpack + cuBLAS GEMM (``M > 4``):** Unpacks compact row tiles (``TILE_N=1024``,
     <= 20 MiB temporary workspace) into FP16/BF16 directly in a single fused Triton pass and calls
     cuBLAS TensorCore ``F.linear``, delivering full TensorCore prefill speed while keeping peak
     scratchpad memory tiny and never materializing full FP16 model weights in VRAM.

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
    def _tq_gemv_m1_kernel(
        X_ptr,       # [K_pad] fp16/bf16/fp32
        W_ptr,       # [N, K_packed] uint8 (or int8 for 8-bit)
        S_ptr,       # [N, N_blk] fp16
        C_ptr,       # [16] fp32 centroids (unused when USE_LUT=False)
        Y_ptr,       # [N] fp32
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
        offs_k = tl.arange(0, BLOCK_K)

        if N_BITS == 4:
            bo = offs_k >> 1
            sh = (offs_k & 1) << 2
        elif N_BITS == 3:
            bo = (offs_k // 8) * 3 + ((offs_k % 8) * 3) // 8
            sh = ((offs_k % 8) * 3) % 8
            bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
        elif N_BITS == 6:
            bo = (offs_k // 4) * 3 + ((offs_k % 4) * 6) // 8
            sh = ((offs_k % 4) * 6) % 8
            bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for blk in range(0, N_blk):
            x_blk = tl.load(X_ptr + blk * BLOCK_K + offs_k).to(tl.float32)
            sc = tl.load(S_ptr + offs_n * ss_n + blk * ss_b, mask=n_mask, other=0.0).to(tl.float32)
            w_base = W_ptr + offs_n[:, None] * sw_n + (blk * PACKED_BLK_BYTES) * sw_k

            if N_BITS == 8:
                q_val = tl.load(w_base + offs_k[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.int8).to(tl.float32)
                w = q_val * sc[:, None]
            elif N_BITS == 4:
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = (b0 >> sh[None, :]) & 0x0F
                if USE_LUT:
                    w = tl.load(C_ptr + q.to(tl.int32)) * sc[:, None]
                else:
                    w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]
            elif N_BITS == 3:
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x07
                if USE_LUT:
                    w = tl.load(C_ptr + q.to(tl.int32)) * sc[:, None]
                else:
                    w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]
            elif N_BITS == 6:
                b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
                q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x3F
                w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]

            acc += tl.sum(w * x_blk[None, :], axis=1)

        tl.store(Y_ptr + offs_n, acc, mask=n_mask)

    @triton.jit
    def _tq_unpack_tile_kernel(
        W_ptr,       # [N_tile, K_packed] uint8 (or int8)
        S_ptr,       # [N_tile, N_blk] fp16
        C_ptr,       # [16] fp32 centroids (unused when USE_LUT=False)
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
        offs_k = tl.arange(0, BLOCK_K)

        sc = tl.load(S_ptr + offs_n * ss_n + pid_b * ss_b, mask=n_mask, other=0.0).to(tl.float32)
        w_base = W_ptr + offs_n[:, None] * sw_n + (pid_b * PACKED_BLK_BYTES) * sw_k

        if N_BITS == 8:
            q_val = tl.load(w_base + offs_k[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.int8).to(tl.float32)
            w = q_val * sc[:, None]
        elif N_BITS == 4:
            bo = offs_k >> 1
            sh = (offs_k & 1) << 2
            b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
            q = (b0 >> sh[None, :]) & 0x0F
            if USE_LUT:
                w = tl.load(C_ptr + q.to(tl.int32)) * sc[:, None]
            else:
                w = (q.to(tl.float32) - Q_ZERO) * sc[:, None]
        elif N_BITS == 3:
            bo = (offs_k // 8) * 3 + ((offs_k % 8) * 3) // 8
            sh = ((offs_k % 8) * 3) % 8
            bo_hi = tl.minimum(bo + 1, PACKED_BLK_BYTES - 1)
            b0 = tl.load(w_base + bo[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
            b1 = tl.load(w_base + bo_hi[None, :] * sw_k, mask=n_mask[:, None], other=0).to(tl.uint32)
            q = ((b0 | (b1 << 8)) >> sh[None, :]) & 0x07
            if USE_LUT:
                w = tl.load(C_ptr + q.to(tl.int32)) * sc[:, None]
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
    centroids: torch.Tensor | None,  # [2^n_bits] fp32 on same CUDA device
    tile_n: int = 1024,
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
    s_c = scales.contiguous()
    c_buf = centroids.contiguous() if (use_lut and centroids is not None) else torch.empty(1, device=dev, dtype=torch.float32)
    q_zero = float((1 << (n_bits - 1)) - 1)

    if M <= 4:
        out = torch.empty((M, N), device=dev, dtype=x_c.dtype)
        y_f32 = torch.empty((N,), device=dev, dtype=torch.float32)
        block_n = 32 if N >= 32 else 16
        grid = (triton.cdiv(N, block_n),)
        for mi in range(M):
            _tq_gemv_m1_kernel[grid](
                x_c[mi],
                w_c,
                s_c,
                c_buf,
                y_f32,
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
            out[mi].copy_(y_f32)
        return out

    # Prefill / batched path (M > 4): fused Triton row-tile unpack (<= ~20 MiB workspace) + cuBLAS TensorCore GEMM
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
            c_buf,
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
