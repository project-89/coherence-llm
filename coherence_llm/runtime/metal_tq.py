"""Native Apple Silicon Metal Compute Shaders for True Bit-Packed ``PackedTQLinear`` (W3/W4/W6/W8).

Compiles native Metal Shading Language (MSL) compute kernels on demand via
``torch.mps.compile_shader`` (built directly into PyTorch MPS — zero external toolchain or
Objective-C++ glue required) with per-configuration caching:

  1. **Single-Launch Fused Decode GEMV (``M <= 4``):**
     Cooperatively loads ``x`` (with on-the-fly zero-padding for unaligned ``in_features``),
     applies ``int8`` RHT signs + **in-register ``simd_shuffle_xor`` Walsh-Hadamard butterfly**
     inside threadgroup SRAM, streams coalesced bit-packed ``W3/W4/W6/W8`` weights directly into
     registers (3-byte 24-bit triplets for W3/W6, byte/uint16 nibbles for W4, int8 words for W8),
     dequantizes via constant-memory N(0,1) Lloyd-Max LUT or symmetric uniform scale, fuses
     optional bias addition, and writes directly to ``out`` in **ONE Metal kernel dispatch**.
  2. **Prefill Fused RHT + Vectorized Tile Unpack + MPS TensorCore GEMM (``M > 4``):**
     Runs one fused ``simd_shuffle_xor`` RHT pass on ``x`` and unpacks compact ``TILE_N=2048``
     row tiles directly into MPS memory for Metal ``torch.matmul``.

Supports ``float16``, ``bfloat16``, and ``float32`` across ``block_size in (32, 64, 128, 256)``
and ``n_bits in (3, 4, 6, 8)``.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

import torch


def has_metal_tq() -> bool:
    if os.environ.get("COHERENCE_DISABLE_METAL_TQ", "0") == "1":
        return False
    return bool(
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    )


def can_use_metal_tq(device: torch.device, dtype: torch.dtype, n_bits: int, block_size: int) -> bool:
    if not has_metal_tq():
        return False
    if device.type != "mps":
        return False
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if n_bits not in (3, 4, 6, 8):
        return False
    if block_size not in (32, 64, 128, 256):
        return False
    return True


_DTYPE_MSL = {
    torch.float16: "half",
    torch.bfloat16: "bfloat",
    torch.float32: "float",
}


def _wht_msl_helper(block_k: int) -> str:
    """Emit exact in-SIMD-group (32-lane) Walsh-Hadamard butterfly matching walsh_hadamard_transform."""
    if block_k == 32:
        return """
static inline void wht_block_32(
    device const T* x_row,
    device const char* signs_blk,
    int in_f,
    int blk_start,
    uint lane,
    threadgroup float* dst
) {
    int k0 = blk_start + int(lane);
    float v0 = (k0 < in_f) ? (float(x_row[k0]) * float(signs_blk[lane])) : 0.0f;
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float p0 = simd_shuffle_xor(v0, m);
        v0 = ((lane & m) == 0u) ? (v0 + p0) : (p0 - v0);
    }
    dst[lane] = v0 * 0.1767766952966369f;
}
"""
    if block_k == 64:
        return """
static inline void wht_block_64(
    device const T* x_row,
    device const char* signs_blk,
    int in_f,
    int blk_start,
    uint lane,
    threadgroup float* dst
) {
    int i0 = int(lane * 2u);
    int i1 = i0 + 1;
    int k0 = blk_start + i0;
    int k1 = blk_start + i1;
    float v0 = (k0 < in_f) ? (float(x_row[k0]) * float(signs_blk[i0])) : 0.0f;
    float v1 = (k1 < in_f) ? (float(x_row[k1]) * float(signs_blk[i1])) : 0.0f;
    // Stage h = 1 (local)
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a; v1 = b;
    // Stages h = 2, 4, 8, 16, 32 (5 SIMD-group XOR shuffles)
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float p0 = simd_shuffle_xor(v0, m);
        float p1 = simd_shuffle_xor(v1, m);
        bool lo = (lane & m) == 0u;
        v0 = lo ? (v0 + p0) : (p0 - v0);
        v1 = lo ? (v1 + p1) : (p1 - v1);
    }
    dst[i0] = v0 * 0.125f;
    dst[i1] = v1 * 0.125f;
}
"""
    if block_k == 128:
        return """
static inline void wht_block_128(
    device const T* x_row,
    device const char* signs_blk,
    int in_f,
    int blk_start,
    uint lane,
    threadgroup float* dst
) {
    int i0 = int(lane * 4u);
    int k0 = blk_start + i0;
    float v0 = (k0     < in_f) ? (float(x_row[k0    ]) * float(signs_blk[i0    ])) : 0.0f;
    float v1 = (k0 + 1 < in_f) ? (float(x_row[k0 + 1]) * float(signs_blk[i0 + 1])) : 0.0f;
    float v2 = (k0 + 2 < in_f) ? (float(x_row[k0 + 2]) * float(signs_blk[i0 + 2])) : 0.0f;
    float v3 = (k0 + 3 < in_f) ? (float(x_row[k0 + 3]) * float(signs_blk[i0 + 3])) : 0.0f;
    // Stage h = 1
    float a0 = v0 + v1, b0 = v0 - v1, a1 = v2 + v3, b1 = v2 - v3;
    // Stage h = 2
    v0 = a0 + a1; v2 = a0 - a1;
    v1 = b0 + b1; v3 = b0 - b1;
    // Stages h = 4, 8, 16, 32, 64
    for (uint m = 1u; m < 32u; m <<= 1u) {
        float p0 = simd_shuffle_xor(v0, m);
        float p1 = simd_shuffle_xor(v1, m);
        float p2 = simd_shuffle_xor(v2, m);
        float p3 = simd_shuffle_xor(v3, m);
        bool lo = (lane & m) == 0u;
        v0 = lo ? (v0 + p0) : (p0 - v0);
        v1 = lo ? (v1 + p1) : (p1 - v1);
        v2 = lo ? (v2 + p2) : (p2 - v2);
        v3 = lo ? (v3 + p3) : (p3 - v3);
    }
    constexpr float inv_s = 0.08838834764831845f;
    dst[i0    ] = v0 * inv_s;
    dst[i0 + 1] = v1 * inv_s;
    dst[i0 + 2] = v2 * inv_s;
    dst[i0 + 3] = v3 * inv_s;
}
"""
    # block_k == 256
    return """
static inline void wht_block_256(
    device const T* x_row,
    device const char* signs_blk,
    int in_f,
    int blk_start,
    uint lane,
    threadgroup float* dst
) {
    int i0 = int(lane * 8u);
    float v[8];
    for (int j = 0; j < 8; ++j) {
        int kj = blk_start + i0 + j;
        v[j] = (kj < in_f) ? (float(x_row[kj]) * float(signs_blk[i0 + j])) : 0.0f;
    }
    for (int h = 1; h < 8; h <<= 1) {
        for (int i = 0; i < 8; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (uint m = 1u; m < 32u; m <<= 1u) {
        bool lo = (lane & m) == 0u;
        for (int j = 0; j < 8; ++j) {
            float p = simd_shuffle_xor(v[j], m);
            v[j] = lo ? (v[j] + p) : (p - v[j]);
        }
    }
    for (int j = 0; j < 8; ++j) {
        dst[i0 + j] = v[j] * 0.0625f;
    }
}
"""


def _build_msl_source(dtype: torch.dtype, n_bits: int, block_k: int, use_lut: bool, do_rht: bool) -> str:
    t_name = _DTYPE_MSL[dtype]
    packed_blk = {8: block_k, 6: (block_k // 4) * 3, 4: block_k // 2, 3: (block_k // 8) * 3}[n_bits]
    q_zero = float((1 << (n_bits - 1)) - 1)
    # T_BLKS blocks cached in threadgroup SRAM (<= 4 KiB per tile)
    t_blks = 16 if block_k <= 64 else (8 if block_k == 128 else 4)
    wht_fn = f"wht_block_{block_k}"
    wht_helper = _wht_msl_helper(block_k)

    # Emit exact bit-packed inner dot over one tile of [b0 .. b0 + nb_tile) blocks in s_x!
    if n_bits == 4:
        deq_lo = "c_lm4[q_lo]" if use_lut else f"(float(q_lo) - {q_zero}f)"
        deq_hi = "c_lm4[q_hi]" if use_lut else f"(float(q_hi) - {q_zero}f)"
        n_bytes_per_lane = packed_blk // 32
        deq_u = "c_lm4[q]" if use_lut else f"(float(q) - {q_zero}f)"
        if n_bytes_per_lane == 1:
            # block_k == 64: 4-block coalesced 32-bit loads (128 bytes/SIMD-group) + tail
            dot_body = f"""
            int bl = 0;
            for (; bl + 4 <= nb_tile; bl += 4) {{
                device const uint* wp32 = (device const uint*)(w_row + (b0 + bl) * 32);
                uint raw = wp32[lane];
                int sub_b = int(lane >> 3);
                int sub_k = int((lane & 7u) << 3);
                float sc = float(s_row[b0 + bl + sub_b]);
                threadgroup const float* xb = s_x + (bl + sub_b) * 64 + sub_k;
                float bd = 0.0f;
                for (int u = 0; u < 8; ++u) {{
                    uint q = (raw >> (u * 4)) & 0x0Fu;
                    bd += {deq_u} * xb[u];
                }}
                acc += bd * sc;
            }}
            for (; bl < nb_tile; ++bl) {{
                int b = b0 + bl;
                float sc = float(s_row[b]);
                uchar raw = w_row[b * {packed_blk} + int(lane)];
                uint q_lo = uint(raw & 0x0Fu);
                uint q_hi = uint((raw >> 4) & 0x0Fu);
                threadgroup const float* xb = s_x + bl * {block_k} + int(lane) * 2;
                acc += ({deq_lo} * xb[0] + {deq_hi} * xb[1]) * sc;
            }}
"""
        elif n_bytes_per_lane == 2:
            # block_k == 128: 2-block coalesced 32-bit loads (128 bytes/SIMD-group) + tail
            dot_body = f"""
            int bl = 0;
            for (; bl + 2 <= nb_tile; bl += 2) {{
                device const uint* wp32 = (device const uint*)(w_row + (b0 + bl) * 64);
                uint raw = wp32[lane];
                int sub_b = int(lane >> 4);
                int sub_k = int((lane & 15u) << 3);
                float sc = float(s_row[b0 + bl + sub_b]);
                threadgroup const float* xb = s_x + (bl + sub_b) * 128 + sub_k;
                float bd = 0.0f;
                for (int u = 0; u < 8; ++u) {{
                    uint q = (raw >> (u * 4)) & 0x0Fu;
                    bd += {deq_u} * xb[u];
                }}
                acc += bd * sc;
            }}
            for (; bl < nb_tile; ++bl) {{
                int b = b0 + bl;
                float sc = float(s_row[b]);
                device const uchar* wb = w_row + b * {packed_blk} + int(lane) * 2;
                threadgroup const float* xb = s_x + bl * {block_k} + int(lane) * 4;
                uchar r0 = wb[0]; uchar r1 = wb[1];
                uint q_lo = uint(r0 & 0x0Fu); uint q_hi = uint((r0 >> 4) & 0x0Fu);
                float bd = {deq_lo} * xb[0] + {deq_hi} * xb[1];
                q_lo = uint(r1 & 0x0Fu); q_hi = uint((r1 >> 4) & 0x0Fu);
                bd += {deq_lo} * xb[2] + {deq_hi} * xb[3];
                acc += bd * sc;
            }}
"""
        elif n_bytes_per_lane == 4:
            # block_k == 256: 1-block coalesced 32-bit load (128 bytes/SIMD-group)
            dot_body = f"""
            for (int bl = 0; bl < nb_tile; ++bl) {{
                int b = b0 + bl;
                float sc = float(s_row[b]);
                device const uint* wp32 = (device const uint*)(w_row + b * 128);
                uint raw = wp32[lane];
                threadgroup const float* xb = s_x + bl * 256 + int(lane) * 8;
                float bd = 0.0f;
                for (int u = 0; u < 8; ++u) {{
                    uint q = (raw >> (u * 4)) & 0x0Fu;
                    bd += {deq_u} * xb[u];
                }}
                acc += bd * sc;
            }}
"""
        else:
            # block_k == 32: 16 bytes -> lanes 0..15 read 1 byte each
            dot_body = f"""
            if (lane < 16u) {{
                for (int bl = 0; bl < nb_tile; ++bl) {{
                    int b = b0 + bl;
                    float sc = float(s_row[b]);
                    uchar raw = w_row[b * {packed_blk} + int(lane)];
                    uint q_lo = uint(raw & 0x0Fu);
                    uint q_hi = uint((raw >> 4) & 0x0Fu);
                    threadgroup const float* xb = s_x + bl * {block_k} + int(lane) * 2;
                    acc += ({deq_lo} * xb[0] + {deq_hi} * xb[1]) * sc;
                }}
            }}
"""
        unpack_body = f"""
        int elem_base = b * {block_k} + int(lane) * {max(2, block_k // 32)};
        device const uchar* wb = w_row + b * {packed_blk};
        device T* ob = out_row + b * {block_k};
        float sc = float(s_row[b]);
        for (int bi = int(lane); bi < {packed_blk}; bi += 32) {{
            uchar raw = wb[bi];
            uint q_lo = uint(raw & 0x0Fu);
            uint q_hi = uint((raw >> 4) & 0x0Fu);
            ob[2 * bi    ] = T(({deq_lo}) * sc);
            ob[2 * bi + 1] = T(({deq_hi}) * sc);
        }}
        (void)elem_base;
"""
    elif n_bits == 8:
        elems_per_lane = block_k // 32
        dot_body = f"""
            for (int bl = 0; bl < nb_tile; ++bl) {{
                int b = b0 + bl;
                float sc = float(s_row[b]);
                device const char* wb = ((device const char*)w_row) + b * {packed_blk} + int(lane) * {elems_per_lane};
                threadgroup const float* xb = s_x + bl * {block_k} + int(lane) * {elems_per_lane};
                float bd = 0.0f;
                for (int u = 0; u < {elems_per_lane}; ++u) {{
                    bd += float(wb[u]) * xb[u];
                }}
                acc += bd * sc;
            }}
"""
        unpack_body = f"""
        device const char* wb = ((device const char*)w_row) + b * {packed_blk};
        device T* ob = out_row + b * {block_k};
        float sc = float(s_row[b]);
        for (int ki = int(lane); ki < {block_k}; ki += 32) {{
            ob[ki] = T(float(wb[ki]) * sc);
        }}
"""
    elif n_bits == 6:
        # 4 x 6-bit weights per 3 bytes -> n_triplets = block_k / 4
        n_trip = block_k // 4
        dot_body = f"""
            int total_trip = nb_tile * {n_trip};
            for (int ti = int(lane); ti < total_trip; ti += 32) {{
                int bl = ti / {n_trip};
                int tr = ti - bl * {n_trip};
                int b = b0 + bl;
                float sc = float(s_row[b]);
                device const uchar* p = w_row + b * {packed_blk} + tr * 3;
                uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
                threadgroup const float* xb = s_x + bl * {block_k} + tr * 4;
                float bd = (float( v        & 0x3Fu) - {q_zero}f) * xb[0]
                         + (float((v >>  6) & 0x3Fu) - {q_zero}f) * xb[1]
                         + (float((v >> 12) & 0x3Fu) - {q_zero}f) * xb[2]
                         + (float((v >> 18) & 0x3Fu) - {q_zero}f) * xb[3];
                acc += bd * sc;
            }}
"""
        unpack_body = f"""
        device const uchar* wb = w_row + b * {packed_blk};
        device T* ob = out_row + b * {block_k};
        float sc = float(s_row[b]);
        for (int tr = int(lane); tr < {n_trip}; tr += 32) {{
            device const uchar* p = wb + tr * 3;
            uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
            ob[tr * 4    ] = T((float( v        & 0x3Fu) - {q_zero}f) * sc);
            ob[tr * 4 + 1] = T((float((v >>  6) & 0x3Fu) - {q_zero}f) * sc);
            ob[tr * 4 + 2] = T((float((v >> 12) & 0x3Fu) - {q_zero}f) * sc);
            ob[tr * 4 + 3] = T((float((v >> 18) & 0x3Fu) - {q_zero}f) * sc);
        }}
"""
    else:  # n_bits == 3
        # 8 x 3-bit weights per 3 bytes -> n_triplets = block_k / 8
        n_trip = block_k // 8
        deq3 = (lambda q_expr: f"c_lm3[{q_expr}]") if use_lut else (lambda q_expr: f"(float({q_expr}) - {q_zero}f)")
        dot_body = f"""
            int total_trip = nb_tile * {n_trip};
            for (int ti = int(lane); ti < total_trip; ti += 32) {{
                int bl = ti / {n_trip};
                int tr = ti - bl * {n_trip};
                int b = b0 + bl;
                float sc = float(s_row[b]);
                device const uchar* p = w_row + b * {packed_blk} + tr * 3;
                uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
                threadgroup const float* xb = s_x + bl * {block_k} + tr * 8;
                float bd = {deq3("v & 7u")} * xb[0]
                         + {deq3("(v >> 3) & 7u")} * xb[1]
                         + {deq3("(v >> 6) & 7u")} * xb[2]
                         + {deq3("(v >> 9) & 7u")} * xb[3]
                         + {deq3("(v >> 12) & 7u")} * xb[4]
                         + {deq3("(v >> 15) & 7u")} * xb[5]
                         + {deq3("(v >> 18) & 7u")} * xb[6]
                         + {deq3("(v >> 21) & 7u")} * xb[7];
                acc += bd * sc;
            }}
"""
        unpack_body = f"""
        device const uchar* wb = w_row + b * {packed_blk};
        device T* ob = out_row + b * {block_k};
        float sc = float(s_row[b]);
        for (int tr = int(lane); tr < {n_trip}; tr += 32) {{
            device const uchar* p = wb + tr * 3;
            uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
            ob[tr * 8    ] = T(({deq3("v & 7u")}) * sc);
            ob[tr * 8 + 1] = T(({deq3("(v >> 3) & 7u")}) * sc);
            ob[tr * 8 + 2] = T(({deq3("(v >> 6) & 7u")}) * sc);
            ob[tr * 8 + 3] = T(({deq3("(v >> 9) & 7u")}) * sc);
            ob[tr * 8 + 4] = T(({deq3("(v >> 12) & 7u")}) * sc);
            ob[tr * 8 + 5] = T(({deq3("(v >> 15) & 7u")}) * sc);
            ob[tr * 8 + 6] = T(({deq3("(v >> 18) & 7u")}) * sc);
            ob[tr * 8 + 7] = T(({deq3("(v >> 21) & 7u")}) * sc);
        }}
"""

    if do_rht:
        load_tile_x = f"""
        for (int bl = int(sg); bl < nb_tile; bl += 4) {{
            int b = b0 + bl;
            {wht_fn}(x_row, signs + b * {block_k}, in_f, b * {block_k}, lane, s_x + bl * {block_k});
        }}
"""
    else:
        load_tile_x = f"""
        int total_k = nb_tile * {block_k};
        int base_k = b0 * {block_k};
        for (int idx = int(tid); idx < total_k; idx += 128) {{
            int gk = base_k + idx;
            s_x[idx] = (gk < in_f) ? float(x_row[gk]) : 0.0f;
        }}
"""

    return f"""
#include <metal_stdlib>
using namespace metal;

using T = {t_name};

constant float c_lm4[16] = {{
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
}};
constant float c_lm3[8] = {{
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
}};

{wht_helper}

// Single-launch fused RHT + vectorized packed GEMV (+ optional bias) for M <= 4
// Grid: (ceil(N/4), M, 1) threadgroups of 128 threads (4 SIMD-groups x 32 lanes = 4 rows/TG)
kernel void tq_gemv_fused(
    device const T* x            [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const half* scales    [[buffer(2)]],
    device const char* signs     [[buffer(3)]],
    device const T* bias         [[buffer(4)]],
    device T* out                [[buffer(5)]],
    constant int& N              [[buffer(6)]],
    constant int& in_f           [[buffer(7)]],
    constant int& N_blk          [[buffer(8)]],
    constant int& has_bias       [[buffer(9)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint3 tid3                   [[thread_position_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {{
    uint tid = tid3.x;
    threadgroup float s_x[{t_blks * block_k}];
    int mi = int(tg_id.y);
    int row = int(tg_id.x) * 4 + int(sg);
    int safe_row = min(row, N - 1);
    device const T* x_row = x + long(mi) * long(in_f);
    device const uchar* w_row = w_packed + long(safe_row) * long(N_blk) * {packed_blk};
    device const half* s_row = scales + long(safe_row) * long(N_blk);

    float acc = 0.0f;
    for (int b0 = 0; b0 < N_blk; b0 += {t_blks}) {{
        int nb_tile = min({t_blks}, N_blk - b0);
        {load_tile_x}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row < N) {{
            {dot_body}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (row < N) {{
        acc = simd_sum(acc);
        if (lane == 0u) {{
            if (has_bias != 0) {{
                acc += float(bias[row]);
            }}
            out[long(mi) * long(N) + long(row)] = T(acc);
        }}
    }}
}}

// Prefill fused RHT kernel: 1 SIMD-group per (m, block) -> [M, N_blk * BLOCK_K]
kernel void tq_rht_forward(
    device const T* x            [[buffer(0)]],
    device const char* signs     [[buffer(1)]],
    device T* x_rot              [[buffer(2)]],
    constant int& in_f           [[buffer(3)]],
    constant int& N_blk          [[buffer(4)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {{
    threadgroup float s_tmp[{block_k}];
    int mi = int(tg_id.y);
    int b = int(tg_id.x);
    device const T* x_row = x + long(mi) * long(in_f);
    {wht_fn}(x_row, signs + b * {block_k}, in_f, b * {block_k}, lane, s_tmp);
    device T* dst = x_rot + long(mi) * long(N_blk * {block_k}) + long(b * {block_k});
    for (int k = int(lane); k < {block_k}; k += 32) {{
        dst[k] = T(s_tmp[k]);
    }}
}}

// Prefill vectorized tile unpack kernel: 1 SIMD-group per (row, block) -> [N_tile, K_pad]
kernel void tq_unpack_tile(
    device const uchar* w_packed [[buffer(0)]],
    device const half* scales    [[buffer(1)]],
    device T* out_tile           [[buffer(2)]],
    constant int& N_tile         [[buffer(3)]],
    constant int& N_blk          [[buffer(4)]],
    uint3 tg_id                  [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]
) {{
    int row = int(tg_id.x) * 4 + int(sg);
    int b = int(tg_id.y);
    if (row >= N_tile || b >= N_blk) return;
    device const uchar* w_row = w_packed + long(row) * long(N_blk) * {packed_blk};
    device const half* s_row = scales + long(row) * long(N_blk);
    device T* out_row = out_tile + long(row) * long(N_blk * {block_k});
    {unpack_body}
}}
"""


@lru_cache(maxsize=64)
def _compile_metal_lib(dtype: torch.dtype, n_bits: int, block_size: int, use_lut: bool, do_rht: bool) -> Any:
    src = _build_msl_source(dtype, n_bits, block_size, use_lut, do_rht)
    return torch.mps.compile_shader(src)


_DUMMY_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _dummy_buf(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.zeros(1, device=device, dtype=dtype)
        _DUMMY_CACHE[key] = t
    return t


def metal_tq_linear(
    x_2d: torch.Tensor,              # [M, in_features] UNROTATED, UNPADDED!
    q_packed: torch.Tensor,          # [N, K_packed] uint8 or int8
    scales: torch.Tensor,            # [N, N_blk] fp16
    *,
    n_bits: int,
    block_size: int,
    use_lut: bool,
    do_rht: bool,
    signs_i8: torch.Tensor | None,   # [K_pad] int8 (+1/-1) when do_rht=True
    bias: torch.Tensor | None = None,
    tile_n: int = 2048,
) -> tuple[torch.Tensor, str] | None:
    """Execute native Apple Metal fused RHT+GEMV (``M <= 4``) or fused RHT+tile unpack+GEMM (``M > 4``)."""
    dev = x_2d.device
    dt = x_2d.dtype
    if not can_use_metal_tq(dev, dt, n_bits, block_size):
        return None
    M, in_f = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(q_packed.shape[0])
    if M == 0 or N == 0:
        return torch.empty((M, N), device=dev, dtype=dt), ("metal_gemv" if M <= 4 else "metal_tile")
    N_blk = int(scales.shape[1])
    K_pad = N_blk * block_size
    if do_rht and signs_i8 is None:
        return None

    lib = _compile_metal_lib(dt, n_bits, block_size, bool(use_lut), bool(do_rht))
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    w_c = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    if w_c.dtype == torch.int8:
        w_c = w_c.view(torch.uint8)
    s_c = scales if (scales.dtype == torch.float16 and scales.is_contiguous()) else scales.to(dtype=torch.float16).contiguous()
    sg_c = (signs_i8 if signs_i8.is_contiguous() else signs_i8.contiguous()) if (do_rht and signs_i8 is not None) else _dummy_buf(dev, torch.int8)
    has_bias = 1 if bias is not None else 0
    if bias is not None:
        b_c = bias if (bias.device == dev and bias.dtype == dt and bias.is_contiguous()) else bias.to(device=dev, dtype=dt).contiguous()
    else:
        b_c = _dummy_buf(dev, dt)

    if M <= 4:
        out = torch.empty((M, N), device=dev, dtype=dt)
        n_tgs_x = (N + 3) // 4
        lib.tq_gemv_fused(
            x_c,
            w_c,
            s_c,
            sg_c,
            b_c,
            out,
            N,
            in_f,
            N_blk,
            has_bias,
            threads=(n_tgs_x * 128, M, 1),
            group_size=(128, 1, 1),
        )
        return out, "metal_gemv"

    # Prefill path (M > 4): 1-launch Metal RHT (if RHT) + vectorized tile unpack + MPS matmul
    if do_rht:
        x_rot = torch.empty((M, K_pad), device=dev, dtype=dt)
        lib.tq_rht_forward(
            x_c,
            sg_c,
            x_rot,
            in_f,
            N_blk,
            threads=(N_blk * 32, M, 1),
            group_size=(32, 1, 1),
        )
    elif K_pad > in_f:
        x_rot = torch.cat([x_c, torch.zeros((M, K_pad - in_f), device=dev, dtype=dt)], dim=1)
    else:
        x_rot = x_c

    out = torch.empty((M, N), device=dev, dtype=dt)
    step = max(64, int(tile_n))
    w_tile = torch.empty((min(step, N), K_pad), device=dev, dtype=dt)
    for n0 in range(0, N, step):
        n1 = min(N, n0 + step)
        nt = n1 - n0
        wt = w_tile[:nt]
        n_tgs_x = (nt + 3) // 4
        lib.tq_unpack_tile(
            w_c[n0:n1],
            s_c[n0:n1],
            wt,
            nt,
            N_blk,
            threads=(n_tgs_x * 128, N_blk, 1),
            group_size=(128, 1, 1),
        )
        if n0 == 0 and n1 == N:
            torch.matmul(x_rot, wt.t(), out=out)
        else:
            out[:, n0:n1].copy_(torch.matmul(x_rot, wt.t()))
    if bias is not None:
        out.add_(b_c)
    return out, "metal_tile"
