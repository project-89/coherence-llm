// Native C++17 Multi-Threaded Fused RHT + Bit-Packed TQ Linear Kernel (W3 / W4 / W6 / W8).
//
// Zero external dependencies; compiled once per content hash via clang++/g++ (-O3 -std=c++17 -pthread)
// and loaded via ctypes for 10-30x faster pure-CPU inference without ever materializing full FP16/FP32
// weight matrices.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

alignas(64) constexpr float C_LM4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

alignas(64) constexpr float C_LM3[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static inline void wht_inplace(float* v, int block_k) {
    for (int h = 1; h < block_k; h <<= 1) {
        for (int i = 0; i < block_k; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    float inv_s = 1.0f / std::sqrt(static_cast<float>(block_k));
    for (int i = 0; i < block_k; ++i) {
        v[i] *= inv_s;
    }
}

static inline float dot_row_f32(
    const float* x_rot,
    const uint8_t* w_row,
    const uint16_t* s_row,
    int n_blk,
    int block_k,
    int n_bits,
    int use_lut
) {
    float total = 0.0f;
    if (n_bits == 4) {
        const int pb = block_k >> 1;
        if (use_lut) {
            for (int b = 0; b < n_blk; ++b) {
                const float sc = fp16_to_f32(s_row[b]);
                const uint8_t* wp = w_row + b * pb;
                const float* xp = x_rot + b * block_k;
                float bd = 0.0f;
                for (int i = 0; i < pb; ++i) {
                    uint8_t byte = wp[i];
                    bd += C_LM4[byte & 0x0Fu] * xp[2 * i]
                        + C_LM4[(byte >> 4) & 0x0Fu] * xp[2 * i + 1];
                }
                total += bd * sc;
            }
        } else {
            for (int b = 0; b < n_blk; ++b) {
                const float sc = fp16_to_f32(s_row[b]);
                const uint8_t* wp = w_row + b * pb;
                const float* xp = x_rot + b * block_k;
                float bd = 0.0f;
                for (int i = 0; i < pb; ++i) {
                    uint8_t byte = wp[i];
                    bd += (static_cast<float>(byte & 0x0Fu) - 7.0f) * xp[2 * i]
                        + (static_cast<float>((byte >> 4) & 0x0Fu) - 7.0f) * xp[2 * i + 1];
                }
                total += bd * sc;
            }
        }
    } else if (n_bits == 8) {
        const int8_t* w_i8 = reinterpret_cast<const int8_t*>(w_row);
        for (int b = 0; b < n_blk; ++b) {
            const float sc = fp16_to_f32(s_row[b]);
            const int8_t* wp = w_i8 + b * block_k;
            const float* xp = x_rot + b * block_k;
            float bd = 0.0f;
            for (int i = 0; i < block_k; ++i) {
                bd += static_cast<float>(wp[i]) * xp[i];
            }
            total += bd * sc;
        }
    } else if (n_bits == 6) {
        const int n_trip = block_k >> 2;
        const int pb = n_trip * 3;
        for (int b = 0; b < n_blk; ++b) {
            const float sc = fp16_to_f32(s_row[b]);
            const uint8_t* wp = w_row + b * pb;
            const float* xp = x_rot + b * block_k;
            float bd = 0.0f;
            for (int tr = 0; tr < n_trip; ++tr) {
                const uint8_t* p = wp + tr * 3;
                uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
                const float* xq = xp + tr * 4;
                bd += (static_cast<float>( v        & 0x3Fu) - 31.0f) * xq[0]
                    + (static_cast<float>((v >>  6) & 0x3Fu) - 31.0f) * xq[1]
                    + (static_cast<float>((v >> 12) & 0x3Fu) - 31.0f) * xq[2]
                    + (static_cast<float>((v >> 18) & 0x3Fu) - 31.0f) * xq[3];
            }
            total += bd * sc;
        }
    } else if (n_bits == 3) {
        const int n_trip = block_k >> 3;
        const int pb = n_trip * 3;
        for (int b = 0; b < n_blk; ++b) {
            const float sc = fp16_to_f32(s_row[b]);
            const uint8_t* wp = w_row + b * pb;
            const float* xp = x_rot + b * block_k;
            float bd = 0.0f;
            for (int tr = 0; tr < n_trip; ++tr) {
                const uint8_t* p = wp + tr * 3;
                uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
                const float* xq = xp + tr * 8;
                if (use_lut) {
                    bd += C_LM3[ v        & 7u] * xq[0]
                        + C_LM3[(v >>  3) & 7u] * xq[1]
                        + C_LM3[(v >>  6) & 7u] * xq[2]
                        + C_LM3[(v >>  9) & 7u] * xq[3]
                        + C_LM3[(v >> 12) & 7u] * xq[4]
                        + C_LM3[(v >> 15) & 7u] * xq[5]
                        + C_LM3[(v >> 18) & 7u] * xq[6]
                        + C_LM3[(v >> 21) & 7u] * xq[7];
                } else {
                    bd += (static_cast<float>( v        & 7u) - 3.0f) * xq[0]
                        + (static_cast<float>((v >>  3) & 7u) - 3.0f) * xq[1]
                        + (static_cast<float>((v >>  6) & 7u) - 3.0f) * xq[2]
                        + (static_cast<float>((v >>  9) & 7u) - 3.0f) * xq[3]
                        + (static_cast<float>((v >> 12) & 7u) - 3.0f) * xq[4]
                        + (static_cast<float>((v >> 15) & 7u) - 3.0f) * xq[5]
                        + (static_cast<float>((v >> 18) & 7u) - 3.0f) * xq[6]
                        + (static_cast<float>((v >> 21) & 7u) - 3.0f) * xq[7];
                }
            }
            total += bd * sc;
        }
    }
    return total;
}

}  // namespace

extern "C" {

// Fused RHT + bit-packed linear forward on CPU (f32 activations & output).
void packed_tq_cpu_linear_f32(
    const float* x,            // [M, in_f]
    const uint8_t* w_packed,   // [N, K_packed]
    const uint16_t* scales,    // [N, N_blk] fp16
    const int8_t* signs,       // [K_pad] (+1/-1) or nullptr when do_rht == 0
    const float* bias,         // [N] or nullptr
    float* out,                // [M, N]
    int64_t M,
    int64_t N,
    int64_t in_f,
    int64_t n_blk,
    int64_t block_k,
    int64_t n_bits,
    int64_t use_lut,
    int64_t do_rht
) {
    if (M <= 0 || N <= 0) return;
    const int64_t k_pad = n_blk * block_k;
    int64_t pb = block_k;
    if (n_bits == 4) pb = block_k >> 1;
    else if (n_bits == 6) pb = (block_k >> 2) * 3;
    else if (n_bits == 3) pb = (block_k >> 3) * 3;
    const int64_t row_w_stride = n_blk * pb;

    // Step 1: Prepare rotated/padded activations x_rot [M, k_pad]
    std::vector<float> x_rot(static_cast<size_t>(M * k_pad), 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        const float* xm = x + m * in_f;
        float* rm = x_rot.data() + m * k_pad;
        if (do_rht && signs != nullptr) {
            for (int64_t k = 0; k < in_f; ++k) {
                rm[k] = xm[k] * static_cast<float>(signs[k]);
            }
            for (int64_t b = 0; b < n_blk; ++b) {
                wht_inplace(rm + b * block_k, static_cast<int>(block_k));
            }
        } else {
            std::memcpy(rm, xm, static_cast<size_t>(in_f) * sizeof(float));
        }
    }

    // Step 2: Parallel row GEMV/GEMM across CPU cores when work is large enough to amortize threads
    unsigned hw = std::thread::hardware_concurrency();
    int n_threads = (N >= 512 && hw > 1) ? static_cast<int>(std::min<int64_t>(hw, (N + 127) / 128)) : 1;
    auto worker = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w_packed + r * row_w_stride;
            const uint16_t* sr = scales + r * n_blk;
            const float bv = (bias != nullptr) ? bias[r] : 0.0f;
            for (int64_t m = 0; m < M; ++m) {
                out[m * N + r] = dot_row_f32(
                    x_rot.data() + m * k_pad,
                    wr,
                    sr,
                    static_cast<int>(n_blk),
                    static_cast<int>(block_k),
                    static_cast<int>(n_bits),
                    static_cast<int>(use_lut)
                ) + bv;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, N);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_threads));
        int64_t chunk = (N + n_threads - 1) / n_threads;
        for (int t = 0; t < n_threads; ++t) {
            int64_t r0 = t * chunk;
            int64_t r1 = std::min(N, r0 + chunk);
            if (r0 < r1) {
                threads.emplace_back(worker, r0, r1);
            }
        }
        for (auto& th : threads) th.join();
    }
}

}  // extern "C"
