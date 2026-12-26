// Pure C++17 Fused Bit-Packed 3-Bit KIVI Arena Unpack Micro-Kernel
// Zero external dependencies (compiles cleanly with clang++ or g++ -O3 -std=c++17 -shared -fPIC).
// Unpacks ONLY the requested unique block IDs directly from a contiguous bit-packed
// 3-bit uint8 arena (8 x 3-bit values packed into 3 bytes, exact 3.0 bits/elem) + IEEE-754
// float16 scale/min metadata into contiguous float32 output tensors in a single pass.

#include <cstdint>
#include <cstring>

namespace {

// Exact IEEE-754 binary16 -> binary32 bit conversion (no hardware F16C requirement).
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal fp16 -> normalized fp32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static inline void unpack_3bit_row_k(
    const uint8_t* __restrict__ src_bytes,
    const float* __restrict__ k_scale_row,
    const float* __restrict__ k_min_row,
    float* __restrict__ dst_row,
    int64_t d_h
) {
    int64_t d = 0;
    int64_t b = 0;
    for (; d + 8 <= d_h; d += 8, b += 3) {
        uint32_t p0 = src_bytes[b];
        uint32_t p1 = src_bytes[b + 1];
        uint32_t p2 = src_bytes[b + 2];
        uint32_t w  = p0 | (p1 << 8) | (p2 << 16);
        dst_row[d + 0] = float((w >>  0) & 7u) * k_scale_row[d + 0] + k_min_row[d + 0];
        dst_row[d + 1] = float((w >>  3) & 7u) * k_scale_row[d + 1] + k_min_row[d + 1];
        dst_row[d + 2] = float((w >>  6) & 7u) * k_scale_row[d + 2] + k_min_row[d + 2];
        dst_row[d + 3] = float((w >>  9) & 7u) * k_scale_row[d + 3] + k_min_row[d + 3];
        dst_row[d + 4] = float((w >> 12) & 7u) * k_scale_row[d + 4] + k_min_row[d + 4];
        dst_row[d + 5] = float((w >> 15) & 7u) * k_scale_row[d + 5] + k_min_row[d + 5];
        dst_row[d + 6] = float((w >> 18) & 7u) * k_scale_row[d + 6] + k_min_row[d + 6];
        dst_row[d + 7] = float((w >> 21) & 7u) * k_scale_row[d + 7] + k_min_row[d + 7];
    }
    if (d < d_h) {
        uint32_t p0 = src_bytes[b];
        uint32_t p1 = src_bytes[b + 1];
        uint32_t p2 = src_bytes[b + 2];
        uint32_t w  = p0 | (p1 << 8) | (p2 << 16);
        for (int64_t r = 0; d + r < d_h; ++r) {
            uint32_t q = (w >> (r * 3)) & 7u;
            dst_row[d + r] = float(q) * k_scale_row[d + r] + k_min_row[d + r];
        }
    }
}

static inline void unpack_3bit_row_v(
    const uint8_t* __restrict__ src_bytes,
    float v_scale,
    float v_min,
    float* __restrict__ dst_row,
    int64_t d_h
) {
    int64_t d = 0;
    int64_t b = 0;
    for (; d + 8 <= d_h; d += 8, b += 3) {
        uint32_t p0 = src_bytes[b];
        uint32_t p1 = src_bytes[b + 1];
        uint32_t p2 = src_bytes[b + 2];
        uint32_t w  = p0 | (p1 << 8) | (p2 << 16);
        dst_row[d + 0] = float((w >>  0) & 7u) * v_scale + v_min;
        dst_row[d + 1] = float((w >>  3) & 7u) * v_scale + v_min;
        dst_row[d + 2] = float((w >>  6) & 7u) * v_scale + v_min;
        dst_row[d + 3] = float((w >>  9) & 7u) * v_scale + v_min;
        dst_row[d + 4] = float((w >> 12) & 7u) * v_scale + v_min;
        dst_row[d + 5] = float((w >> 15) & 7u) * v_scale + v_min;
        dst_row[d + 6] = float((w >> 18) & 7u) * v_scale + v_min;
        dst_row[d + 7] = float((w >> 21) & 7u) * v_scale + v_min;
    }
    if (d < d_h) {
        uint32_t p0 = src_bytes[b];
        uint32_t p1 = src_bytes[b + 1];
        uint32_t p2 = src_bytes[b + 2];
        uint32_t w  = p0 | (p1 << 8) | (p2 << 16);
        for (int64_t r = 0; d + r < d_h; ++r) {
            uint32_t q = (w >> (r * 3)) & 7u;
            dst_row[d + r] = float(q) * v_scale + v_min;
        }
    }
}

}  // namespace

extern "C" {

// Fused unpack of U_uniq blocks from contiguous arena:
//   k_packed : [cap, B, n_kv, n_g, g_eff, d_packed] uint8
//   k_min    : [cap, B, n_kv, n_g, d_h] uint16 (IEEE-754 fp16)
//   k_scale  : [cap, B, n_kv, n_g, d_h] uint16 (IEEE-754 fp16)
//   v_packed : [cap, B, n_kv, n_tok, d_packed] uint8
//   v_min    : [cap, B, n_kv, n_tok] uint16 (IEEE-754 fp16)
//   v_scale  : [cap, B, n_kv, n_tok] uint16 (IEEE-754 fp16)
//   uniq_ids : [U_uniq] int64
// Writes contiguous outputs:
//   k_out    : [B, n_kv, U_uniq, n_tok, d_h] float32
//   v_out    : [B, n_kv, U_uniq, n_tok, d_h] float32
void unpack_kivi3_arena_f32(
    const uint8_t* __restrict__ k_packed,
    const uint16_t* __restrict__ k_min_u16,
    const uint16_t* __restrict__ k_scale_u16,
    const uint8_t* __restrict__ v_packed,
    const uint16_t* __restrict__ v_min_u16,
    const uint16_t* __restrict__ v_scale_u16,
    const int64_t* __restrict__ uniq_ids,
    int64_t U_uniq,
    int64_t B_batch,
    int64_t n_kv,
    int64_t n_g,
    int64_t g_eff,
    int64_t n_tok,
    int64_t d_h,
    int64_t d_packed,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    // Stack buffer for converted fp32 k_min/k_scale (supports d_h up to 1024 cleanly)
    float ks_buf[1024];
    float km_buf[1024];
    const bool use_stack = (d_h <= 1024);

    const int64_t k_blk_stride = B_batch * n_kv * n_g * g_eff * d_packed;
    const int64_t km_blk_stride = B_batch * n_kv * n_g * d_h;
    const int64_t v_blk_stride = B_batch * n_kv * n_tok * d_packed;
    const int64_t vm_blk_stride = B_batch * n_kv * n_tok;

    for (int64_t ui = 0; ui < U_uniq; ++ui) {
        const int64_t bid = uniq_ids[ui];
        const uint8_t* kp_blk = k_packed + bid * k_blk_stride;
        const uint16_t* km_blk = k_min_u16 + bid * km_blk_stride;
        const uint16_t* ks_blk = k_scale_u16 + bid * km_blk_stride;
        const uint8_t* vp_blk = v_packed + bid * v_blk_stride;
        const uint16_t* vm_blk = v_min_u16 + bid * vm_blk_stride;
        const uint16_t* vs_blk = v_scale_u16 + bid * vm_blk_stride;

        for (int64_t bi = 0; bi < B_batch; ++bi) {
            for (int64_t hi = 0; hi < n_kv; ++hi) {
                const int64_t bh = bi * n_kv + hi;
                float* ko_bh = k_out + ((bh * U_uniq + ui) * n_tok) * d_h;
                float* vo_bh = v_out + ((bh * U_uniq + ui) * n_tok) * d_h;

                // Unpack K across groups (handling optional trailing k_pad cleanly via t < n_tok)
                for (int64_t gi = 0; gi < n_g; ++gi) {
                    const int64_t t_base = gi * g_eff;
                    if (t_base >= n_tok) break;
                    const int64_t t_end = (t_base + g_eff < n_tok) ? (t_base + g_eff) : n_tok;
                    const uint16_t* km_g = km_blk + (bh * n_g + gi) * d_h;
                    const uint16_t* ks_g = ks_blk + (bh * n_g + gi) * d_h;
                    const uint8_t* kp_g = kp_blk + (bh * n_g + gi) * g_eff * d_packed;

                    if (use_stack) {
                        for (int64_t d = 0; d < d_h; ++d) {
                            km_buf[d] = fp16_to_fp32(km_g[d]);
                            ks_buf[d] = fp16_to_fp32(ks_g[d]);
                        }
                        for (int64_t t = t_base; t < t_end; ++t) {
                            const uint8_t* src = kp_g + (t - t_base) * d_packed;
                            unpack_3bit_row_k(src, ks_buf, km_buf, ko_bh + t * d_h, d_h);
                        }
                    } else {
                        for (int64_t t = t_base; t < t_end; ++t) {
                            const uint8_t* src = kp_g + (t - t_base) * d_packed;
                            float* dst = ko_bh + t * d_h;
                            for (int64_t d = 0; d < d_h; ++d) {
                                int64_t g8 = d >> 3;
                                int64_t rem = d & 7;
                                int64_t bit_off = rem * 3;
                                int64_t bi_off = g8 * 3 + (bit_off >> 3);
                                int64_t sh = bit_off & 7;
                                uint32_t lo = src[bi_off];
                                uint32_t hi_b = (bi_off + 1 < d_packed) ? src[bi_off + 1] : 0u;
                                uint32_t q = ((lo | (hi_b << 8)) >> sh) & 7u;
                                dst[d] = float(q) * fp16_to_fp32(ks_g[d]) + fp16_to_fp32(km_g[d]);
                            }
                        }
                    }
                }

                // Unpack V per token
                const uint8_t* vp_bh = vp_blk + bh * n_tok * d_packed;
                const uint16_t* vm_bh = vm_blk + bh * n_tok;
                const uint16_t* vs_bh = vs_blk + bh * n_tok;
                for (int64_t t = 0; t < n_tok; ++t) {
                    const float vm = fp16_to_fp32(vm_bh[t]);
                    const float vs = fp16_to_fp32(vs_bh[t]);
                    unpack_3bit_row_v(vp_bh + t * d_packed, vs, vm, vo_bh + t * d_h, d_h);
                }
            }
        }
    }
}

}  // extern "C"
