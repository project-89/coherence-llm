// Native Compiled CUDA C++ Warp-Shuffle Fused RHT + Bit-Packed TQ Linear Kernels (W3 / W4 / W6 / W8).
//
// Zero PyTorch C++ header or ninja dependency: compiles cleanly in ~2s via `nvcc -O3 --shared -Xcompiler -fPIC`
// and loads via ctypes (`< 2 us` Python->CUDA launch overhead, 100% torch.cuda.CUDAGraph-compatible).
//
// Fuses into ONE single CUDA kernel launch for decode (M <= 4):
//   1. Unaligned zero-padding (in_features -> padded_in)
//   2. int8 RHT sign flip + 5-cycle in-warp __shfl_xor_sync Walsh-Hadamard butterfly in SRAM
//   3. Vectorized coalesced bit-packed weight loads (W4 byte/uint16, W8 uint32, W3/W6 24-bit triplets)
//   4. 1-cycle __constant__ N(0,1) Lloyd-Max LUT or symmetric uniform dequant
//   5. FP32 accumulation + optional bias add + output cast (FP16 / BF16 / FP32)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct alignas(2) bf16_bits_t {
    uint16_t raw;
};

__constant__ float C_LM4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

__constant__ float C_LM3[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<bf16_bits_t>(bf16_bits_t v) {
    return __uint_as_float(static_cast<uint32_t>(v.raw) << 16);
}

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ bf16_bits_t from_f32<bf16_bits_t>(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return bf16_bits_t{static_cast<uint16_t>((u >> 16) | 0x0040u)};
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rb = 0x7FFFu + lsb;
    return bf16_bits_t{static_cast<uint16_t>((u + rb) >> 16)};
}

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
    return v;
}

template <typename T, int BLOCK_K>
__device__ __forceinline__ void warp_wht_block(
    const T* __restrict__ x_row,
    const int8_t* __restrict__ signs_blk,
    int in_f,
    int blk_start,
    int lane,
    float* __restrict__ dst
) {
    if constexpr (BLOCK_K == 32) {
        int k0 = blk_start + lane;
        float v0 = (k0 < in_f) ? (to_f32(x_row[k0]) * static_cast<float>(signs_blk[lane])) : 0.0f;
        #pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
            v0 = ((lane & m) == 0) ? (v0 + p0) : (p0 - v0);
        }
        dst[lane] = v0 * 0.1767766952966369f;
    } else if constexpr (BLOCK_K == 64) {
        int i0 = lane << 1;
        int k0 = blk_start + i0;
        float v0 = (k0     < in_f) ? (to_f32(x_row[k0    ]) * static_cast<float>(signs_blk[i0    ])) : 0.0f;
        float v1 = (k0 + 1 < in_f) ? (to_f32(x_row[k0 + 1]) * static_cast<float>(signs_blk[i0 + 1])) : 0.0f;
        float a = v0 + v1;
        float b = v0 - v1;
        v0 = a; v1 = b;
        #pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
            float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
            bool lo = (lane & m) == 0;
            v0 = lo ? (v0 + p0) : (p0 - v0);
            v1 = lo ? (v1 + p1) : (p1 - v1);
        }
        dst[i0    ] = v0 * 0.125f;
        dst[i0 + 1] = v1 * 0.125f;
    } else if constexpr (BLOCK_K == 128) {
        int i0 = lane << 2;
        int k0 = blk_start + i0;
        float v0 = (k0     < in_f) ? (to_f32(x_row[k0    ]) * static_cast<float>(signs_blk[i0    ])) : 0.0f;
        float v1 = (k0 + 1 < in_f) ? (to_f32(x_row[k0 + 1]) * static_cast<float>(signs_blk[i0 + 1])) : 0.0f;
        float v2 = (k0 + 2 < in_f) ? (to_f32(x_row[k0 + 2]) * static_cast<float>(signs_blk[i0 + 2])) : 0.0f;
        float v3 = (k0 + 3 < in_f) ? (to_f32(x_row[k0 + 3]) * static_cast<float>(signs_blk[i0 + 3])) : 0.0f;
        float a0 = v0 + v1, b0 = v0 - v1, a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0 + a1; v2 = a0 - a1;
        v1 = b0 + b1; v3 = b0 - b1;
        #pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
            float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
            float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
            float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
            bool lo = (lane & m) == 0;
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
    } else {  // BLOCK_K == 256
        int i0 = lane << 3;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int kj = blk_start + i0 + j;
            v[j] = (kj < in_f) ? (to_f32(x_row[kj]) * static_cast<float>(signs_blk[i0 + j])) : 0.0f;
        }
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
            #pragma unroll
            for (int i = 0; i < 8; i += 2 * h) {
                #pragma unroll
                for (int j = 0; j < h; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + h];
                    v[i + j] = a + b;
                    v[i + j + h] = a - b;
                }
            }
        }
        #pragma unroll
        for (int m = 1; m < 32; m <<= 1) {
            bool lo = (lane & m) == 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p = __shfl_xor_sync(0xffffffffu, v[j], m);
                v[j] = lo ? (v[j] + p) : (p - v[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[i0 + j] = v[j] * 0.0625f;
        }
    }
}

template <int N_BITS, int BLOCK_K>
__host__ __device__ constexpr int packed_blk_bytes_fn() {
    if constexpr (N_BITS == 8) return BLOCK_K;
    if constexpr (N_BITS == 6) return (BLOCK_K / 4) * 3;
    if constexpr (N_BITS == 4) return BLOCK_K / 2;
    return (BLOCK_K / 8) * 3;
}

template <typename T, int N_BITS, int BLOCK_K, bool USE_LUT, bool DO_RHT>
__global__ void tq_gemv_fused_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    const int8_t* __restrict__ signs,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int N,
    int in_f,
    int N_blk,
    int has_bias
) {
    constexpr int T_BLKS = (BLOCK_K <= 64) ? 16 : ((BLOCK_K == 128) ? 8 : 4);
    constexpr int PB = packed_blk_bytes_fn<N_BITS, BLOCK_K>();
    constexpr float Q_ZERO = static_cast<float>((1 << (N_BITS - 1)) - 1);

    __shared__ float s_x[T_BLKS * BLOCK_K];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mi = blockIdx.y;
    const int row = blockIdx.x * 4 + warp;

    const int safe_row = (row < N) ? row : (N - 1);
    const T* x_row = x + static_cast<int64_t>(mi) * in_f;
    const uint8_t* w_row = w_packed + static_cast<int64_t>(safe_row) * N_blk * PB;
    const __half* s_row = scales + static_cast<int64_t>(safe_row) * N_blk;

    // Warp-register LUTs (1-cycle __shfl_sync broadcast — eliminates Turing/Ampere
    // constant-cache serialization when 32 lanes decode random W3/W4 indices!)
    float lut_reg = 0.0f;
    if constexpr (USE_LUT && N_BITS == 4) {
        lut_reg = C_LM4[lane & 15];
    } else if constexpr (USE_LUT && N_BITS == 3) {
        lut_reg = C_LM3[lane & 7];
    }

    float acc = 0.0f;

    for (int b0 = 0; b0 < N_blk; b0 += T_BLKS) {
        const int nb_tile = (N_blk - b0 < T_BLKS) ? (N_blk - b0) : T_BLKS;

        if constexpr (DO_RHT) {
            for (int bl = warp; bl < nb_tile; bl += 4) {
                int b = b0 + bl;
                warp_wht_block<T, BLOCK_K>(x_row, signs + b * BLOCK_K, in_f, b * BLOCK_K, lane, s_x + bl * BLOCK_K);
            }
        } else {
            const int total_k = nb_tile * BLOCK_K;
            const int base_k = b0 * BLOCK_K;
            for (int idx = tid; idx < total_k; idx += 128) {
                int gk = base_k + idx;
                s_x[idx] = (gk < in_f) ? to_f32(x_row[gk]) : 0.0f;
            }
        }
        __syncthreads();

        if (row < N) {
            if constexpr (N_BITS == 4) {
                if constexpr (BLOCK_K == 64) {
                    int bl = 0;
                    for (; bl + 4 <= nb_tile; bl += 4) {
                        const uint32_t* wp32 = reinterpret_cast<const uint32_t*>(w_row + (b0 + bl) * 32);
                        uint32_t raw = wp32[lane];
                        int sub_b = lane >> 3;
                        int sub_k = (lane & 7) << 3;
                        float sc = __half2float(s_row[b0 + bl + sub_b]);
                        const float* xb = s_x + (bl + sub_b) * 64 + sub_k;
                        float bd = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            int q = static_cast<int>((raw >> (u * 4)) & 0x0Fu);
                            float v = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q) : (static_cast<float>(q) - Q_ZERO);
                            bd += v * xb[u];
                        }
                        acc += bd * sc;
                    }
                    for (; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        uint8_t raw = w_row[b * PB + lane];
                        int q0 = static_cast<int>(raw & 0x0Fu);
                        int q1 = static_cast<int>((raw >> 4) & 0x0Fu);
                        const float* xb = s_x + bl * 64 + (lane << 1);
                        float v0 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q0) : (static_cast<float>(q0) - Q_ZERO);
                        float v1 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q1) : (static_cast<float>(q1) - Q_ZERO);
                        acc += (v0 * xb[0] + v1 * xb[1]) * sc;
                    }
                } else if constexpr (BLOCK_K == 128) {
                    int bl = 0;
                    for (; bl + 2 <= nb_tile; bl += 2) {
                        const uint32_t* wp32 = reinterpret_cast<const uint32_t*>(w_row + (b0 + bl) * 64);
                        uint32_t raw = wp32[lane];
                        int sub_b = lane >> 4;
                        int sub_k = (lane & 15) << 3;
                        float sc = __half2float(s_row[b0 + bl + sub_b]);
                        const float* xb = s_x + (bl + sub_b) * 128 + sub_k;
                        float bd = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            int q = static_cast<int>((raw >> (u * 4)) & 0x0Fu);
                            float v = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q) : (static_cast<float>(q) - Q_ZERO);
                            bd += v * xb[u];
                        }
                        acc += bd * sc;
                    }
                    for (; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(w_row + b * PB);
                        uint16_t raw = wp16[lane];
                        int q0 = static_cast<int>(raw & 0x0Fu);
                        int q1 = static_cast<int>((raw >> 4) & 0x0Fu);
                        int q2 = static_cast<int>((raw >> 8) & 0x0Fu);
                        int q3 = static_cast<int>((raw >> 12) & 0x0Fu);
                        const float* xb = s_x + bl * 128 + (lane << 2);
                        float bd;
                        if constexpr (USE_LUT) {
                            bd = __shfl_sync(0xffffffffu, lut_reg, q0) * xb[0]
                               + __shfl_sync(0xffffffffu, lut_reg, q1) * xb[1]
                               + __shfl_sync(0xffffffffu, lut_reg, q2) * xb[2]
                               + __shfl_sync(0xffffffffu, lut_reg, q3) * xb[3];
                        } else {
                            bd = (static_cast<float>(q0) - Q_ZERO) * xb[0]
                               + (static_cast<float>(q1) - Q_ZERO) * xb[1]
                               + (static_cast<float>(q2) - Q_ZERO) * xb[2]
                               + (static_cast<float>(q3) - Q_ZERO) * xb[3];
                        }
                        acc += bd * sc;
                    }
                } else if constexpr (BLOCK_K == 256) {
                    for (int bl = 0; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        const uint32_t* wp32 = reinterpret_cast<const uint32_t*>(w_row + b * PB);
                        uint32_t raw = wp32[lane];
                        const float* xb = s_x + bl * 256 + (lane << 3);
                        float bd = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            int q = static_cast<int>((raw >> (u * 4)) & 0x0Fu);
                            float v = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q) : (static_cast<float>(q) - Q_ZERO);
                            bd += v * xb[u];
                        }
                        acc += bd * sc;
                    }
                } else {  // BLOCK_K == 32 (convergent 32-lane warp shuffle)
                    for (int bl = 0; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        bool active = (lane < 16);
                        float sc = active ? __half2float(s_row[b]) : 0.0f;
                        uint8_t raw = active ? w_row[b * PB + lane] : 0u;
                        int q0 = static_cast<int>(raw & 0x0Fu);
                        int q1 = static_cast<int>((raw >> 4) & 0x0Fu);
                        float v0 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q0) : (static_cast<float>(q0) - Q_ZERO);
                        float v1 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q1) : (static_cast<float>(q1) - Q_ZERO);
                        if (active) {
                            const float* xb = s_x + bl * 32 + (lane << 1);
                            acc += (v0 * xb[0] + v1 * xb[1]) * sc;
                        }
                    }
                }
            } else if constexpr (N_BITS == 8) {
                const int8_t* w_i8 = reinterpret_cast<const int8_t*>(w_row);
                if constexpr (BLOCK_K == 64) {
                    int bl = 0;
                    for (; bl + 2 <= nb_tile; bl += 2) {
                        const char4* wp4 = reinterpret_cast<const char4*>(w_i8 + (b0 + bl) * 64);
                        char4 q = wp4[lane];
                        int sub_b = lane >> 4;
                        int sub_k = (lane & 15) << 2;
                        float sc = __half2float(s_row[b0 + bl + sub_b]);
                        const float* xb = s_x + (bl + sub_b) * 64 + sub_k;
                        float bd = static_cast<float>(q.x) * xb[0]
                                 + static_cast<float>(q.y) * xb[1]
                                 + static_cast<float>(q.z) * xb[2]
                                 + static_cast<float>(q.w) * xb[3];
                        acc += bd * sc;
                    }
                    for (; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        const int8_t* wp = w_i8 + b * 64 + (lane << 1);
                        const float* xb = s_x + bl * 64 + (lane << 1);
                        acc += (static_cast<float>(wp[0]) * xb[0] + static_cast<float>(wp[1]) * xb[1]) * sc;
                    }
                } else if constexpr (BLOCK_K == 128) {
                    for (int bl = 0; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        const char4* wp4 = reinterpret_cast<const char4*>(w_i8 + b * 128);
                        char4 q = wp4[lane];
                        const float* xb = s_x + bl * 128 + (lane << 2);
                        float bd = static_cast<float>(q.x) * xb[0]
                                 + static_cast<float>(q.y) * xb[1]
                                 + static_cast<float>(q.z) * xb[2]
                                 + static_cast<float>(q.w) * xb[3];
                        acc += bd * sc;
                    }
                } else {
                    constexpr int EPL = BLOCK_K / 32;
                    for (int bl = 0; bl < nb_tile; ++bl) {
                        int b = b0 + bl;
                        float sc = __half2float(s_row[b]);
                        const int8_t* wp = w_i8 + b * BLOCK_K + lane * EPL;
                        const float* xb = s_x + bl * BLOCK_K + lane * EPL;
                        float bd = 0.0f;
                        #pragma unroll
                        for (int u = 0; u < EPL; ++u) {
                            bd += static_cast<float>(wp[u]) * xb[u];
                        }
                        acc += bd * sc;
                    }
                }
            } else if constexpr (N_BITS == 6) {
                constexpr int N_TRIP = BLOCK_K / 4;
                const int total_trip = nb_tile * N_TRIP;
                for (int ti = lane; ti < total_trip; ti += 32) {
                    int bl = ti / N_TRIP;
                    int tr = ti - bl * N_TRIP;
                    int b = b0 + bl;
                    float sc = __half2float(s_row[b]);
                    const uint8_t* p = w_row + b * PB + tr * 3;
                    uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
                    const float* xb = s_x + bl * BLOCK_K + (tr << 2);
                    float bd = (static_cast<float>( v        & 0x3Fu) - Q_ZERO) * xb[0]
                             + (static_cast<float>((v >>  6) & 0x3Fu) - Q_ZERO) * xb[1]
                             + (static_cast<float>((v >> 12) & 0x3Fu) - Q_ZERO) * xb[2]
                             + (static_cast<float>((v >> 18) & 0x3Fu) - Q_ZERO) * xb[3];
                    acc += bd * sc;
                }
            } else {  // N_BITS == 3 (convergent 32-lane warp shuffle)
                constexpr int N_TRIP = BLOCK_K / 8;
                const int total_trip = nb_tile * N_TRIP;
                for (int ti_base = 0; ti_base < total_trip; ti_base += 32) {
                    int ti = ti_base + lane;
                    bool valid = (ti < total_trip);
                    int bl = valid ? (ti / N_TRIP) : 0;
                    int tr = valid ? (ti - bl * N_TRIP) : 0;
                    int b = b0 + bl;
                    float sc = valid ? __half2float(s_row[b]) : 0.0f;
                    uint32_t v = 0u;
                    if (valid) {
                        const uint8_t* p = w_row + b * PB + tr * 3;
                        v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
                    }
                    const float* xb = s_x + bl * BLOCK_K + (tr << 3);
                    float bd = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int q = static_cast<int>((v >> (u * 3)) & 7u);
                        float val = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q) : (static_cast<float>(q) - Q_ZERO);
                        if (valid) {
                            bd += val * xb[u];
                        }
                    }
                    if (valid) {
                        acc += bd * sc;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, m);
        }
        if (lane == 0) {
            if (has_bias != 0) {
                acc += to_f32(bias[row]);
            }
            out[static_cast<int64_t>(mi) * N + row] = from_f32<T>(acc);
        }
    }
}

template <typename T, int BLOCK_K>
__global__ void tq_rht_forward_kernel(
    const T* __restrict__ x,
    const int8_t* __restrict__ signs,
    T* __restrict__ x_rot,
    int in_f,
    int N_blk
) {
    __shared__ float s_tmp[BLOCK_K];
    const int b = blockIdx.x;
    const int mi = blockIdx.y;
    const int lane = threadIdx.x;
    const T* x_row = x + static_cast<int64_t>(mi) * in_f;
    warp_wht_block<T, BLOCK_K>(x_row, signs + b * BLOCK_K, in_f, b * BLOCK_K, lane, s_tmp);
    T* dst = x_rot + static_cast<int64_t>(mi) * N_blk * BLOCK_K + b * BLOCK_K;
    for (int k = lane; k < BLOCK_K; k += 32) {
        dst[k] = from_f32<T>(s_tmp[k]);
    }
}

template <typename T, int N_BITS, int BLOCK_K, bool USE_LUT>
__global__ void tq_unpack_tile_kernel(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ scales,
    T* __restrict__ out_tile,
    int N_tile,
    int N_blk
) {
    constexpr int PB = packed_blk_bytes_fn<N_BITS, BLOCK_K>();
    constexpr float Q_ZERO = static_cast<float>((1 << (N_BITS - 1)) - 1);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    const int b = blockIdx.y;
    if (row >= N_tile || b >= N_blk) return;

    const uint8_t* wb = w_packed + (static_cast<int64_t>(row) * N_blk + b) * PB;
    const float sc = __half2float(scales[static_cast<int64_t>(row) * N_blk + b]);
    T* ob = out_tile + (static_cast<int64_t>(row) * N_blk + b) * BLOCK_K;

    float lut_reg = 0.0f;
    if constexpr (USE_LUT && N_BITS == 4) {
        lut_reg = C_LM4[lane & 15];
    } else if constexpr (USE_LUT && N_BITS == 3) {
        lut_reg = C_LM3[lane & 7];
    }

    if constexpr (N_BITS == 4) {
        for (int bi_base = 0; bi_base < PB; bi_base += 32) {
            int bi = bi_base + lane;
            bool valid = (bi < PB);
            uint8_t raw = valid ? wb[bi] : 0u;
            int q0 = static_cast<int>(raw & 0x0Fu);
            int q1 = static_cast<int>((raw >> 4) & 0x0Fu);
            float v0 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q0) : (static_cast<float>(q0) - Q_ZERO);
            float v1 = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q1) : (static_cast<float>(q1) - Q_ZERO);
            if (valid) {
                ob[2 * bi    ] = from_f32<T>(v0 * sc);
                ob[2 * bi + 1] = from_f32<T>(v1 * sc);
            }
        }
    } else if constexpr (N_BITS == 8) {
        const int8_t* w8 = reinterpret_cast<const int8_t*>(wb);
        for (int k = lane; k < BLOCK_K; k += 32) {
            ob[k] = from_f32<T>(static_cast<float>(w8[k]) * sc);
        }
    } else if constexpr (N_BITS == 6) {
        constexpr int N_TRIP = BLOCK_K / 4;
        for (int tr = lane; tr < N_TRIP; tr += 32) {
            const uint8_t* p = wb + tr * 3;
            uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
            ob[tr * 4    ] = from_f32<T>((static_cast<float>( v        & 0x3Fu) - Q_ZERO) * sc);
            ob[tr * 4 + 1] = from_f32<T>((static_cast<float>((v >>  6) & 0x3Fu) - Q_ZERO) * sc);
            ob[tr * 4 + 2] = from_f32<T>((static_cast<float>((v >> 12) & 0x3Fu) - Q_ZERO) * sc);
            ob[tr * 4 + 3] = from_f32<T>((static_cast<float>((v >> 18) & 0x3Fu) - Q_ZERO) * sc);
        }
    } else {  // N_BITS == 3 (convergent 32-lane warp shuffle)
        constexpr int N_TRIP = BLOCK_K / 8;
        for (int tr_base = 0; tr_base < N_TRIP; tr_base += 32) {
            int tr = tr_base + lane;
            bool valid = (tr < N_TRIP);
            uint32_t v = 0u;
            if (valid) {
                const uint8_t* p = wb + tr * 3;
                v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int q = static_cast<int>((v >> (u * 3)) & 7u);
                float val = USE_LUT ? __shfl_sync(0xffffffffu, lut_reg, q) : (static_cast<float>(q) - Q_ZERO);
                if (valid) {
                    ob[tr * 8 + u] = from_f32<T>(val * sc);
                }
            }
        }
    }
}

template <typename T, int N_BITS, int BLOCK_K>
int dispatch_gemv_flags(
    const void* x, const uint8_t* w, const __half* s, const int8_t* signs, const void* bias, void* out,
    int M, int N, int in_f, int N_blk, int use_lut, int do_rht, int has_bias, cudaStream_t stream
) {
    dim3 grid((N + 3) / 4, M, 1);
    dim3 block(128, 1, 1);
    const T* tx = reinterpret_cast<const T*>(x);
    const T* tb = reinterpret_cast<const T*>(bias);
    T* to = reinterpret_cast<T*>(out);
    if constexpr (N_BITS == 3 || N_BITS == 4) {
        if (use_lut) {
            if (do_rht) tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, true, true><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
            else        tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, true, false><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
        } else {
            if (do_rht) tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, false, true><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
            else        tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, false, false><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
        }
    } else {
        if (do_rht) tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, false, true><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
        else        tq_gemv_fused_kernel<T, N_BITS, BLOCK_K, false, false><<<grid, block, 0, stream>>>(tx, w, s, signs, tb, to, N, in_f, N_blk, has_bias);
    }
    return 0;
}

template <typename T, int N_BITS>
int dispatch_gemv_bk(
    const void* x, const uint8_t* w, const __half* s, const int8_t* signs, const void* bias, void* out,
    int M, int N, int in_f, int N_blk, int block_k, int use_lut, int do_rht, int has_bias, cudaStream_t stream
) {
    switch (block_k) {
        case 32:  return dispatch_gemv_flags<T, N_BITS, 32>(x, w, s, signs, bias, out, M, N, in_f, N_blk, use_lut, do_rht, has_bias, stream);
        case 64:  return dispatch_gemv_flags<T, N_BITS, 64>(x, w, s, signs, bias, out, M, N, in_f, N_blk, use_lut, do_rht, has_bias, stream);
        case 128: return dispatch_gemv_flags<T, N_BITS, 128>(x, w, s, signs, bias, out, M, N, in_f, N_blk, use_lut, do_rht, has_bias, stream);
        case 256: return dispatch_gemv_flags<T, N_BITS, 256>(x, w, s, signs, bias, out, M, N, in_f, N_blk, use_lut, do_rht, has_bias, stream);
        default:  return -1;
    }
}

template <typename T>
int dispatch_gemv_nb(
    const void* x, const uint8_t* w, const __half* s, const int8_t* signs, const void* bias, void* out,
    int M, int N, int in_f, int N_blk, int block_k, int n_bits, int use_lut, int do_rht, int has_bias, cudaStream_t stream
) {
    switch (n_bits) {
        case 4: return dispatch_gemv_bk<T, 4>(x, w, s, signs, bias, out, M, N, in_f, N_blk, block_k, use_lut, do_rht, has_bias, stream);
        case 6: return dispatch_gemv_bk<T, 6>(x, w, s, signs, bias, out, M, N, in_f, N_blk, block_k, use_lut, do_rht, has_bias, stream);
        case 3: return dispatch_gemv_bk<T, 3>(x, w, s, signs, bias, out, M, N, in_f, N_blk, block_k, use_lut, do_rht, has_bias, stream);
        case 8: return dispatch_gemv_bk<T, 8>(x, w, s, signs, bias, out, M, N, in_f, N_blk, block_k, use_lut, do_rht, has_bias, stream);
        default: return -1;
    }
}

template <typename T, int N_BITS, int BLOCK_K>
int dispatch_unpack_lut(
    const uint8_t* w, const __half* s, void* out_tile, int N_tile, int N_blk, int use_lut, cudaStream_t stream
) {
    dim3 grid((N_tile + 3) / 4, N_blk, 1);
    dim3 block(128, 1, 1);
    T* to = reinterpret_cast<T*>(out_tile);
    if constexpr (N_BITS == 3 || N_BITS == 4) {
        if (use_lut) tq_unpack_tile_kernel<T, N_BITS, BLOCK_K, true><<<grid, block, 0, stream>>>(w, s, to, N_tile, N_blk);
        else         tq_unpack_tile_kernel<T, N_BITS, BLOCK_K, false><<<grid, block, 0, stream>>>(w, s, to, N_tile, N_blk);
    } else {
        tq_unpack_tile_kernel<T, N_BITS, BLOCK_K, false><<<grid, block, 0, stream>>>(w, s, to, N_tile, N_blk);
    }
    return 0;
}

template <typename T, int N_BITS>
int dispatch_unpack_bk(
    const uint8_t* w, const __half* s, void* out_tile, int N_tile, int N_blk, int block_k, int use_lut, cudaStream_t stream
) {
    switch (block_k) {
        case 32:  return dispatch_unpack_lut<T, N_BITS, 32>(w, s, out_tile, N_tile, N_blk, use_lut, stream);
        case 64:  return dispatch_unpack_lut<T, N_BITS, 64>(w, s, out_tile, N_tile, N_blk, use_lut, stream);
        case 128: return dispatch_unpack_lut<T, N_BITS, 128>(w, s, out_tile, N_tile, N_blk, use_lut, stream);
        case 256: return dispatch_unpack_lut<T, N_BITS, 256>(w, s, out_tile, N_tile, N_blk, use_lut, stream);
        default:  return -1;
    }
}

template <typename T>
int dispatch_unpack_nb(
    const uint8_t* w, const __half* s, void* out_tile, int N_tile, int N_blk, int block_k, int n_bits, int use_lut, cudaStream_t stream
) {
    switch (n_bits) {
        case 4: return dispatch_unpack_bk<T, 4>(w, s, out_tile, N_tile, N_blk, block_k, use_lut, stream);
        case 6: return dispatch_unpack_bk<T, 6>(w, s, out_tile, N_tile, N_blk, block_k, use_lut, stream);
        case 3: return dispatch_unpack_bk<T, 3>(w, s, out_tile, N_tile, N_blk, block_k, use_lut, stream);
        case 8: return dispatch_unpack_bk<T, 8>(w, s, out_tile, N_tile, N_blk, block_k, use_lut, stream);
        default: return -1;
    }
}

template <typename T>
int dispatch_rht_bk(
    const void* x, const int8_t* signs, void* x_rot, int M, int in_f, int N_blk, int block_k, cudaStream_t stream
) {
    dim3 grid(N_blk, M, 1);
    dim3 block(32, 1, 1);
    const T* tx = reinterpret_cast<const T*>(x);
    T* tr = reinterpret_cast<T*>(x_rot);
    switch (block_k) {
        case 32:  tq_rht_forward_kernel<T, 32><<<grid, block, 0, stream>>>(tx, signs, tr, in_f, N_blk); return 0;
        case 64:  tq_rht_forward_kernel<T, 64><<<grid, block, 0, stream>>>(tx, signs, tr, in_f, N_blk); return 0;
        case 128: tq_rht_forward_kernel<T, 128><<<grid, block, 0, stream>>>(tx, signs, tr, in_f, N_blk); return 0;
        case 256: tq_rht_forward_kernel<T, 256><<<grid, block, 0, stream>>>(tx, signs, tr, in_f, N_blk); return 0;
        default:  return -1;
    }
}

}  // namespace

extern "C" {

// dtype_code: 0 = fp16, 1 = bf16, 2 = fp32
int launch_packed_tq_gemv(
    const void* x,
    const void* w_packed,
    const void* scales,
    const void* signs,
    const void* bias,
    void* out,
    int M,
    int N,
    int in_f,
    int N_blk,
    int block_k,
    int n_bits,
    int use_lut,
    int do_rht,
    int has_bias,
    int dtype_code,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_packed);
    const __half* s = reinterpret_cast<const __half*>(scales);
    const int8_t* sg = reinterpret_cast<const int8_t*>(signs);
    int rc = -2;
    if (dtype_code == 0) rc = dispatch_gemv_nb<__half>(x, w, s, sg, bias, out, M, N, in_f, N_blk, block_k, n_bits, use_lut, do_rht, has_bias, stream);
    else if (dtype_code == 1) rc = dispatch_gemv_nb<bf16_bits_t>(x, w, s, sg, bias, out, M, N, in_f, N_blk, block_k, n_bits, use_lut, do_rht, has_bias, stream);
    else if (dtype_code == 2) rc = dispatch_gemv_nb<float>(x, w, s, sg, bias, out, M, N, in_f, N_blk, block_k, n_bits, use_lut, do_rht, has_bias, stream);
    if (rc != 0) return rc;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int launch_packed_tq_rht(
    const void* x,
    const void* signs,
    void* x_rot,
    int M,
    int in_f,
    int N_blk,
    int block_k,
    int dtype_code,
    void* stream_ptr
) {
    if (M <= 0 || N_blk <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int8_t* sg = reinterpret_cast<const int8_t*>(signs);
    int rc = -2;
    if (dtype_code == 0) rc = dispatch_rht_bk<__half>(x, sg, x_rot, M, in_f, N_blk, block_k, stream);
    else if (dtype_code == 1) rc = dispatch_rht_bk<bf16_bits_t>(x, sg, x_rot, M, in_f, N_blk, block_k, stream);
    else if (dtype_code == 2) rc = dispatch_rht_bk<float>(x, sg, x_rot, M, in_f, N_blk, block_k, stream);
    if (rc != 0) return rc;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

int launch_packed_tq_unpack_tile(
    const void* w_packed,
    const void* scales,
    void* out_tile,
    int N_tile,
    int N_blk,
    int block_k,
    int n_bits,
    int use_lut,
    int dtype_code,
    void* stream_ptr
) {
    if (N_tile <= 0 || N_blk <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_packed);
    const __half* s = reinterpret_cast<const __half*>(scales);
    int rc = -2;
    if (dtype_code == 0) rc = dispatch_unpack_nb<__half>(w, s, out_tile, N_tile, N_blk, block_k, n_bits, use_lut, stream);
    else if (dtype_code == 1) rc = dispatch_unpack_nb<bf16_bits_t>(w, s, out_tile, N_tile, N_blk, block_k, n_bits, use_lut, stream);
    else if (dtype_code == 2) rc = dispatch_unpack_nb<float>(w, s, out_tile, N_tile, N_blk, block_k, n_bits, use_lut, stream);
    if (rc != 0) return rc;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

}  // extern "C"
