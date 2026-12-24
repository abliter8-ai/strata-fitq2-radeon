// Strata FITQ2 packed weights: native wave32 dot products and RDNA3 matrix operations.
// Zero shared-memory codebook LUTs; uses fitq2::decode_row_by_id + 4-lane subwarp 4x4 register transpose + m16n8k32.s32.u8.s8.s32.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#if __has_include("fitq2_swar.h")
#include "fitq2_swar.h"
#elif __has_include("../../include/fitq2_swar.h")
#include "../../include/fitq2_swar.h"
#else
#error "fitq2_swar.h not found in include path"
#endif

namespace strata_fitq2 {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_FITQ2_HD __host__ __device__
#else
#define STRATA_FITQ2_HD
#endif

static constexpr int kNumCodes = 16;
static constexpr uint8_t FITQ2_SLAB_CODE_BASE = 64;  // c1/c2 = 64 + code_idx (0..15) -> 64..79 (disjoint from ncx::C_* and EXL3 k2)
static constexpr float FITQ2_HAD_SCALE = 0.08838834764831844156f;  // 1 / sqrt(128)

STRATA_FITQ2_HD static inline constexpr bool is_slab_code(uint8_t c) {
    return c >= FITQ2_SLAB_CODE_BASE && c < FITQ2_SLAB_CODE_BASE + kNumCodes;
}

STRATA_FITQ2_HD static inline constexpr int slab_code_idx(uint8_t c) {
    return is_slab_code(c) ? int(c - FITQ2_SLAB_CODE_BASE) : -1;
}

STRATA_FITQ2_HD static inline constexpr int slab_code_id(uint8_t c) {
    const int idx = slab_code_idx(c);
    return idx >= 0 ? fitq2::kCodeTable[idx].code_id : -1;
}

STRATA_FITQ2_HD static inline size_t trellis_bytes_from_idx(int code_idx, size_t rows, size_t cols) {
    if (code_idx < 0 || code_idx >= kNumCodes) return 0;
    const uint32_t k_x4 = fitq2::kCodeTable[code_idx].k_x4;
    return (rows * cols * size_t(k_x4)) / 32u;
}

STRATA_FITQ2_HD static inline size_t matrix_pack_bytes_from_idx(int code_idx, size_t rows, size_t cols) {
    if (code_idx < 0 || code_idx >= kNumCodes) return 0;
    // [trellis (rows*cols*k_x4/32) | suh fp16[cols] | svh fp16[rows] | fitq_srow fp32[rows]]
    return trellis_bytes_from_idx(code_idx, rows, cols) + 2u * (cols + rows) + 4u * rows;
}

STRATA_FITQ2_HD static inline float clamped_relu2(float x, float cap = 16.0f) {
    if (!(x > 0.0f)) return 0.0f;
    const float y = cap > 0.0f ? cap * tanhf(x / cap) : x;
    return y * y;
}

// Host/CPU 32-lane warp emulator for mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 + 4x4 subwarp transpose
// so test_basalt_strata_local.py can verify the EXACT warp lane mapping on macOS/Linux without a GPU.
static inline void host_warp_imma_m16n8k32_step(
    int code_id,
    const uint32_t* tile0,
    const uint32_t* tile1,
    const int8_t* xq_rows,   // [8, stride_k], rows 0..7 (zero-padded if < 8)
    int n_valid_rows,
    int stride_k,
    int k_offset,
    int32_t acc_lanes[32][4]) {
    uint32_t r4[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        const uint32_t* tp = (t & 2) ? tile1 : tile0;
        const int row = g + ((t & 1) << 3);
        fitq2::decode_row_by_id(code_id, tp, row, r4[lane]);
    }
    uint32_t a_reg[32][4];
    for (int g = 0; g < 8; ++g) {
        uint32_t s0[4], s1[4], s2[4], s3[4];
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            const int lx1 = l ^ 1;
            const uint32_t x0 = (lx1 & 1) ? r4[lx1][0] : r4[lx1][1];
            const uint32_t x1 = (lx1 & 1) ? r4[lx1][2] : r4[lx1][3];
            s0[t] = (t & 1) ? x0 : r4[l][0];
            s1[t] = (t & 1) ? r4[l][1] : x0;
            s2[t] = (t & 1) ? x1 : r4[l][2];
            s3[t] = (t & 1) ? r4[l][3] : x1;
        }
        for (int t = 0; t < 4; ++t) {
            const int tx2 = t ^ 2;
            const uint32_t y0 = (tx2 & 2) ? s0[tx2] : s2[tx2];
            const uint32_t y1 = (tx2 & 2) ? s1[tx2] : s3[tx2];
            const int l = (g << 2) | t;
            a_reg[l][0] = (t & 2) ? y0 : s0[t];
            a_reg[l][1] = (t & 2) ? y1 : s1[t];
            a_reg[l][2] = (t & 2) ? s2[t] : y0;
            a_reg[l][3] = (t & 2) ? s3[t] : y1;
        }
    }
    uint32_t b_reg[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        uint32_t b0 = 0, b1 = 0;
        if (g < n_valid_rows) {
            std::memcpy(&b0, xq_rows + size_t(g) * stride_k + k_offset + 4 * t, 4);
            std::memcpy(&b1, xq_rows + size_t(g) * stride_k + k_offset + 16 + 4 * t, 4);
        }
        b_reg[lane][0] = b0;
        b_reg[lane][1] = b1;
    }
    // Emulate exact PTX mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 from a_reg and b_reg:
    uint8_t A[16][32];
    int8_t B[32][8];
    for (int g = 0; g < 8; ++g) {
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            for (int e = 0; e < 4; ++e) {
                A[g][4 * t + e]          = uint8_t((a_reg[l][0] >> (8 * e)) & 0xFFu);
                A[g + 8][4 * t + e]      = uint8_t((a_reg[l][1] >> (8 * e)) & 0xFFu);
                A[g][16 + 4 * t + e]     = uint8_t((a_reg[l][2] >> (8 * e)) & 0xFFu);
                A[g + 8][16 + 4 * t + e] = uint8_t((a_reg[l][3] >> (8 * e)) & 0xFFu);
                B[4 * t + e][g]          = int8_t(uint8_t((b_reg[l][0] >> (8 * e)) & 0xFFu));
                B[16 + 4 * t + e][g]     = int8_t(uint8_t((b_reg[l][1] >> (8 * e)) & 0xFFu));
            }
        }
    }
    for (int g = 0; g < 8; ++g) {
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int kk = 0; kk < 32; ++kk) {
                d0 += int32_t(A[g][kk]) * int32_t(B[kk][n0]);
                d1 += int32_t(A[g][kk]) * int32_t(B[kk][n1]);
                d2 += int32_t(A[g + 8][kk]) * int32_t(B[kk][n0]);
                d3 += int32_t(A[g + 8][kk]) * int32_t(B[kk][n1]);
            }
            acc_lanes[l][0] += d0;
            acc_lanes[l][1] += d1;
            acc_lanes[l][2] += d2;
            acc_lanes[l][3] += d3;
        }
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void fwht128_warp(float* smem128, int lane) {
    // smem128 holds 128 floats; 32 lanes of one warp cooperate across 7 butterfly stages.
    #pragma unroll
    for (int stage = 0; stage < 7; ++stage) {
        const int stride = 1 << stage;
        const int mask = stride - 1;
        #pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int pair_id = lane + item * 32;  // 0..63
            const int i0 = ((pair_id >> stage) << (stage + 1)) + (pair_id & mask);
            const int i1 = i0 + stride;
            const float u = smem128[i0];
            const float v = smem128[i1];
            smem128[i0] = u + v;
            smem128[i1] = u - v;
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void mma_u8_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    // Portable wave32 path for HIP and pre-SM80 CUDA.
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    for (int sub_t = 0; sub_t < 4; ++sub_t) {
        const int src_a = (g << 2) | sub_t;
        const uint32_t a0 = __shfl_sync(0xffffffffu, a[0], src_a);
        const uint32_t a1 = __shfl_sync(0xffffffffu, a[1], src_a);
        const uint32_t a2 = __shfl_sync(0xffffffffu, a[2], src_a);
        const uint32_t a3 = __shfl_sync(0xffffffffu, a[3], src_a);
        const int n0 = 2 * t, n1 = 2 * t + 1;
        const uint32_t b0_n0 = __shfl_sync(0xffffffffu, b[0], (n0 << 2) | sub_t);
        const uint32_t b1_n0 = __shfl_sync(0xffffffffu, b[1], (n0 << 2) | sub_t);
        const uint32_t b0_n1 = __shfl_sync(0xffffffffu, b[0], (n1 << 2) | sub_t);
        const uint32_t b1_n1 = __shfl_sync(0xffffffffu, b[1], (n1 << 2) | sub_t);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1151__) || defined(__gfx1200__))
        auto dot = [](uint32_t x, uint32_t y, int c) {
            return __builtin_amdgcn_sudot4(false, x, true, y, c, false);
        };
        d[0] = dot(a2, b1_n0, dot(a0, b0_n0, d[0]));
        d[1] = dot(a2, b1_n1, dot(a0, b0_n1, d[1]));
        d[2] = dot(a3, b1_n0, dot(a1, b0_n0, d[2]));
        d[3] = dot(a3, b1_n1, dot(a1, b0_n1, d[3]));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1030__)
        // RDNA2 has signed dot4. Centre the unsigned weight bytes and restore
        // the missing 128 * sum(activation) once per column for both rows.
        auto dot = [](uint32_t x, uint32_t y, int c) {
            return __builtin_amdgcn_sdot4(x, y, c, false);
        };
        const int c0 = -dot(0x80808080u, b1_n0, dot(0x80808080u, b0_n0, 0));
        const int c1 = -dot(0x80808080u, b1_n1, dot(0x80808080u, b0_n1, 0));
        d[0] = dot(a2 ^ 0x80808080u, b1_n0, dot(a0 ^ 0x80808080u, b0_n0, d[0] + c0));
        d[1] = dot(a2 ^ 0x80808080u, b1_n1, dot(a0 ^ 0x80808080u, b0_n1, d[1] + c1));
        d[2] = dot(a3 ^ 0x80808080u, b1_n0, dot(a1 ^ 0x80808080u, b0_n0, d[2] + c0));
        d[3] = dot(a3 ^ 0x80808080u, b1_n1, dot(a1 ^ 0x80808080u, b0_n1, d[3] + c1));
#else
        for (int e = 0; e < 4; ++e) {
            const int sh = 8 * e;
            const int32_t u00 = int32_t((a0 >> sh) & 0xFFu);
            const int32_t u10 = int32_t((a1 >> sh) & 0xFFu);
            const int32_t u01 = int32_t((a2 >> sh) & 0xFFu);
            const int32_t u11 = int32_t((a3 >> sh) & 0xFFu);
            const int32_t s0_n0 = int32_t(int8_t((b0_n0 >> sh) & 0xFFu));
            const int32_t s1_n0 = int32_t(int8_t((b1_n0 >> sh) & 0xFFu));
            const int32_t s0_n1 = int32_t(int8_t((b0_n1 >> sh) & 0xFFu));
            const int32_t s1_n1 = int32_t(int8_t((b1_n1 >> sh) & 0xFFu));
            d[0] += u00 * s0_n0 + u01 * s1_n0;
            d[1] += u00 * s0_n1 + u01 * s1_n1;
            d[2] += u10 * s0_n0 + u11 * s1_n0;
            d[3] += u10 * s0_n1 + u11 * s1_n1;
        }
#endif
    }
#endif
}

// Each lane decodes ONE row across (tile0, tile1) and executes a 4-shuffle 4x4 subwarp transpose
// into the exact PTX m16n8k32 A fragment registers {a[0], a[1], a[2], a[3]}.
__device__ __forceinline__ void warp_decode_a_k32(
    int code_id,
    const uint32_t* __restrict__ tile0,
    const uint32_t* __restrict__ tile1,
    int lane,
    uint32_t (&a)[4]) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t* tp = (t & 2) ? tile1 : tile0;
    const int row = g + ((t & 1) << 3);
    uint32_t r4[4];
    fitq2::decode_row_by_id(code_id, tp, row, r4);

    // 4-lane subwarp 4x4 register transpose (2 butterfly stages, 4 shuffles total, zero shared memory)
    uint32_t x0 = (t & 1) ? r4[0] : r4[1];
    uint32_t x1 = (t & 1) ? r4[2] : r4[3];
    x0 = __shfl_xor_sync(0xffffffffu, x0, 1);
    x1 = __shfl_xor_sync(0xffffffffu, x1, 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0];
    const uint32_t s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2];
    const uint32_t s3 = (t & 1) ? r4[3] : x1;

    uint32_t y0 = (t & 2) ? s0 : s2;
    uint32_t y1 = (t & 2) ? s1 : s3;
    y0 = __shfl_xor_sync(0xffffffffu, y0, 2);
    y1 = __shfl_xor_sync(0xffffffffu, y1, 2);
    a[0] = (t & 2) ? y0 : s0;
    a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0;
    a[3] = (t & 2) ? s3 : y1;
}

// Two signed bytes share the same scale. The second keeps the rounding
// residual, which matters when a second projection follows the nonlinearity.
__device__ __forceinline__ int32_t pack_activation(int8_t* dst, int lane,
        float v0, float v1, float v2, float v3, float inv) {
    const float values[4] = {v0, v1, v2, v3};
    uint32_t high = 0, low = 0;
    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = values[i] * inv;
        int q = __float2int_rn(v);
        int r = __float2int_rn((v - float(q)) * 128.f);
        high |= uint32_t(uint8_t(q)) << (8 * i);
        low |= uint32_t(uint8_t(r)) << (8 * i);
        sum += 128 * q + r;
    }
    auto* out = reinterpret_cast<uint32_t*>(dst);
    out[lane] = high;
    out[32 + lane] = low;
    return sum;
}

// ============================================================================
// 1. Load-time full BF16 dequantizer: fitq2_linear (for small non-QLin matrices)
// ============================================================================

static __global__ void k_fitq2_unpack_rot(
    const uint32_t* __restrict__ trellis,
    const float* __restrict__ srow,
    float* __restrict__ w_nk,  // [N, K] row-major
    int N, int K,
    int code_id, uint32_t W_words, float centre, float unit) {
    // 1 warp (32 lanes) unpacks two 16x16 tiles along K or 1 tile (lanes 0..15 decode rows 0..15)
    const int tk = blockIdx.x;
    const int tn = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (lane >= 16) return;
    const int nt = N >> 4;
    const uint32_t* tp = trellis + (size_t(tk) * nt + tn) * W_words;
    uint32_t r4[4];
    fitq2::decode_row_by_id(code_id, tp, lane, r4);
    const int n_idx = (tn << 4) + lane;
    const float row_scale = unit * srow[n_idx];
    float* dst = w_nk + size_t(n_idx) * K + (tk << 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = r4[i];
        dst[4 * i + 0] = (float((w >>  0) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 1] = (float((w >>  8) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 2] = (float((w >> 16) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 3] = (float((w >> 24) & 0xFFu) - centre) * row_scale;
    }
}

static __global__ void k_fitq2_unrot_k(
    float* __restrict__ w_nk,
    const __half* __restrict__ suh,
    int N, int K) {
    // grid = (K / 128, N), block = 32 (1 warp per 128-element row block)
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int n = blockIdx.y;
    const int lane = threadIdx.x;
    float* row = w_nk + size_t(n) * K + (kb << 7);
    const __half* sh = suh + (kb << 7);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sm[4 * lane + i] = row[4 * lane + i];
    }
    __syncwarp();
    fwht128_warp(sm, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = 4 * lane + i;
        row[c] = sm[c] * (FITQ2_HAD_SCALE * __half2float(sh[c]));
    }
}

static __global__ void k_fitq2_unrot_n_to_bf16(
    const float* __restrict__ w_nk,
    const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst_nk,
    int N, int K) {
    // grid = (K, N / 128), block = 32 (1 warp per 128-element col block)
    __shared__ float sm[128];
    const int k = blockIdx.x;
    const int nb = blockIdx.y;
    const int lane = threadIdx.x;
    const int n0 = nb << 7;
    const __half* sv = svh + n0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * lane + i;
        sm[r] = w_nk[size_t(n0 + r) * K + k];
    }
    __syncwarp();
    fwht128_warp(sm, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * lane + i;
        const float v = sm[r] * (FITQ2_HAD_SCALE * __half2float(sv[r]));
        dst_nk[size_t(n0 + r) * K + k] = __float2bfloat16(v);
    }
}

static inline cudaError_t fitq2_linear(
    const uint8_t* h_raw,
    size_t nbytes,
    int N,
    int K,
    int code_id,
    __nv_bfloat16* d_dst,
    uint8_t* d_tmp,  // scratch >= nbytes + N*K*sizeof(float) (aligned)
    cudaStream_t s) {
    const int code_idx = fitq2::code_index_from_id(code_id);
    if (code_idx < 0 || (N & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    const auto info = fitq2::kCodeTable[code_idx];
    const size_t tb = trellis_bytes_from_idx(code_idx, size_t(N), size_t(K));
    const size_t need_raw = tb + 2u * size_t(K + N) + 4u * size_t(N);
    if (nbytes < need_raw) return cudaErrorInvalidValue;

    const size_t raw_aligned = (need_raw + 255u) & ~size_t(255u);
    uint8_t* d_raw = d_tmp;
    float* d_f32 = reinterpret_cast<float*>(d_tmp + raw_aligned);

    cudaError_t err = cudaMemcpyAsync(d_raw, h_raw, need_raw, cudaMemcpyHostToDevice, s);
    if (err != cudaSuccess) return err;

    const uint32_t* d_trel = reinterpret_cast<const uint32_t*>(d_raw);
    const __half* d_suh = reinterpret_cast<const __half*>(d_raw + tb);
    const __half* d_svh = reinterpret_cast<const __half*>(d_raw + tb + 2u * size_t(K));
    const float* d_srow = reinterpret_cast<const float*>(d_raw + tb + 2u * size_t(K + N));

    const float centre = 0.5f * float(info.centre_x2);
    const float unit = fitq2::bits_to_f32(info.unit_bits);

    k_fitq2_unpack_rot<<<dim3(K >> 4, N >> 4), 32, 0, s>>>(
        d_trel, d_srow, d_f32, N, K, code_id, info.words_u32, centre, unit);
    k_fitq2_unrot_k<<<dim3(K >> 7, N), 32, 0, s>>>(d_f32, d_suh, N, K);
    k_fitq2_unrot_n_to_bf16<<<dim3(K, N >> 7), 32, 0, s>>>(d_f32, d_svh, d_dst, N, K);
    return cudaGetLastError();
}

// ============================================================================
// 2. Compressed QLin FITQ 2.0 GEMM: fitq2_gemm_bf16 / fitq2_gemm_f32
// ============================================================================

static __global__ void k_fitq2_xrot_q8(
    const __nv_bfloat16* __restrict__ x_in,  // [M, K]
    const __half* __restrict__ suh,          // [K]
    int8_t* __restrict__ xq_out,             // [M, K]
    float* __restrict__ dx_out,              // [M, K/128]
    int32_t* __restrict__ xsum_out,          // [M, K/128]
    int M, int K) {
    // grid = (K / 128, M), block = 32
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int k0 = kb << 7;
    const __nv_bfloat16* xm = x_in + size_t(m) * K + k0;
    const __half* sh = suh + k0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = 4 * lane + i;
        sm[c] = __bfloat162float(xm[c]) * __half2float(sh[c]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    float v0 = sm[4 * lane + 0] * FITQ2_HAD_SCALE;
    float v1 = sm[4 * lane + 1] * FITQ2_HAD_SCALE;
    float v2 = sm[4 * lane + 2] * FITQ2_HAD_SCALE;
    float v3 = sm[4 * lane + 3] * FITQ2_HAD_SCALE;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float dx = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;

    int32_t lsum = pack_activation(xq_out + 2 * (size_t(m) * K + k0), lane, v0, v1, v2, v3, inv);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) {
        const int nb = K >> 7;
        dx_out[m * nb + kb] = dx * (1.f / 128.f);
        xsum_out[m * nb + kb] = lsum;
    }
}

template <typename OutT, bool FusedSk1>
static __global__ void __launch_bounds__(128) k_fitq2_linear_imma(
    const uint32_t* __restrict__ trellis,
    const __half* __restrict__ svh,
    const float* __restrict__ srow,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx_arr,
    const int32_t* __restrict__ xsum_arr,
    float* __restrict__ part_out,  // [sk, M, N] when !FusedSk1
    OutT* __restrict__ y_out,      // [M, ldy] when FusedSk1
    int M, int N, int K, int ldy,
    int code_id, uint32_t W_words, float centre, float unit,
    int sk) {
    // 4 warps = 128 threads -> 128 output cols (blockIdx.x * 128) x up to 8 M rows (blockIdx.y * 8)
    __shared__ float sm_epi[8][128];

    const int n_blk = blockIdx.x;  // 128-col output block
    const int m0 = blockIdx.y * 8;
    const int ks = blockIdx.z;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int nb_k = K >> 7;
    const int kb_per = (nb_k + sk - 1) / sk;
    const int kb0 = ks * kb_per;
    const int kb1 = (kb0 + kb_per < nb_k) ? (kb0 + kb_per) : nb_k;

    const int nt_total = N >> 4;
    const int nt0 = (n_blk << 3) + (warp << 1);
    const int nt1 = nt0 + 1;

#if defined(__gfx1100__) || defined(__gfx1151__)
    // A wave forms 16 token rows by putting the eight activation residuals
    // after the eight primary rows. Each packed weight tile is decoded once.
    using W4 = int __attribute__((ext_vector_type(4)));
    using W8 = int __attribute__((ext_vector_type(8)));
    const int row = lane & 15, odd = lane >> 4;
    const int xm = m0 + (row & 7);
    float acc[2][4] = {};
    for (int kb = kb0; kb < kb1; ++kb) {
        W8 sums[2] = {};
        #pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            W4 a{};
            if (xm < M) {
                const auto* xp = xq + 2 * (size_t(xm) * K + (kb << 7)) + (row >> 3) * 128 + j * 16;
                a = *reinterpret_cast<const W4*>(xp);
            }
            #pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                uint32_t values[4];
                const auto* wp = trellis + (size_t(kb * 8 + j) * nt_total + nt0 + nn) * W_words;
                fitq2::decode_row_by_id(code_id, wp, row, values);
                W4 b{int(values[0]), int(values[1]), int(values[2]), int(values[3])};
                sums[nn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, b, sums[nn], false);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + odd + 2 * i;
            if (m < M) {
                const float dx = dx_arr[m * nb_k + kb];
                const float cs = centre * float(xsum_arr[m * nb_k + kb]);
                #pragma unroll
                for (int nn = 0; nn < 2; ++nn)
                    acc[nn][i] += (float(128 * sums[nn][i] + sums[nn][i + 4]) - cs) * dx;
            }
        }
    }
    #pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
        const int col = ((nt0 + nn) << 4) + row;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int local_m = odd + 2 * i;
            if constexpr (FusedSk1) sm_epi[local_m][col & 127] = acc[nn][i] * (unit * srow[col]);
            else if (m0 + local_m < M) part_out[(size_t(ks) * M + m0 + local_m) * N + col] = acc[nn][i];
        }
    }
    if constexpr (FusedSk1) {
        __syncthreads();
        for (int r = warp; r < 8; r += 4) {
            if (m0 + r < M) {
                fwht128_warp(sm_epi[r], lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = lane * 4 + i;
                    const int col = (n_blk << 7) + c;
                    const float v = sm_epi[r][c] * (FITQ2_HAD_SCALE * __half2float(svh[col]));
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                        y_out[size_t(m0 + r) * ldy + col] = __float2bfloat16(v);
                    else y_out[size_t(m0 + r) * ldy + col] = v;
                }
            }
        }
    }
#else
    float facc0[4] = {0.f, 0.f, 0.f, 0.f};
    float facc1[4] = {0.f, 0.f, 0.f, 0.f};

    const int m_lane_b = m0 + g;
    const bool valid_b = (m_lane_b < M);
    const int m_col0 = m0 + 2 * t;
    const int m_col1 = m0 + 2 * t + 1;

    for (int kb = kb0; kb < kb1; ++kb) {
        int32_t res0[4] = {}, res1[4] = {};
        int32_t iacc0[4] = {0, 0, 0, 0};
        int32_t iacc1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int kt0 = (kb << 3) + (pair << 1);
            const int kt1 = kt0 + 1;

            uint32_t b[2] = {}, residual[2] = {};
            if (valid_b) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                    xq + 2 * (size_t(m_lane_b) * K + (kb << 7)) + pair * 32);
                b[0] = xp[t];
                b[1] = xp[4 + t];
                residual[0] = xp[32 + t];
                residual[1] = xp[36 + t];
            }

            uint32_t a0[4];
            const uint32_t* t00 = trellis + (size_t(kt0) * nt_total + nt0) * W_words;
            const uint32_t* t10 = trellis + (size_t(kt1) * nt_total + nt0) * W_words;
            warp_decode_a_k32(code_id, t00, t10, lane, a0);
            mma_u8_s8_m16n8k32(iacc0, a0, b);
            mma_u8_s8_m16n8k32(res0, a0, residual);

            uint32_t a1[4];
            const uint32_t* t01 = trellis + (size_t(kt0) * nt_total + nt1) * W_words;
            const uint32_t* t11 = trellis + (size_t(kt1) * nt_total + nt1) * W_words;
            warp_decode_a_k32(code_id, t01, t11, lane, a1);
            mma_u8_s8_m16n8k32(iacc1, a1, b);
            mma_u8_s8_m16n8k32(res1, a1, residual);
        }

        const float dx0 = (m_col0 < M) ? dx_arr[m_col0 * nb_k + kb] : 0.f;
        const float dx1 = (m_col1 < M) ? dx_arr[m_col1 * nb_k + kb] : 0.f;
        const float cs0 = (m_col0 < M) ? (centre * float(xsum_arr[m_col0 * nb_k + kb])) : 0.f;
        const float cs1 = (m_col1 < M) ? (centre * float(xsum_arr[m_col1 * nb_k + kb])) : 0.f;

        facc0[0] += (float(128 * iacc0[0] + res0[0]) - cs0) * dx0;
        facc0[1] += (float(128 * iacc0[1] + res0[1]) - cs1) * dx1;
        facc0[2] += (float(128 * iacc0[2] + res0[2]) - cs0) * dx0;
        facc0[3] += (float(128 * iacc0[3] + res0[3]) - cs1) * dx1;

        facc1[0] += (float(128 * iacc1[0] + res1[0]) - cs0) * dx0;
        facc1[1] += (float(128 * iacc1[1] + res1[1]) - cs1) * dx1;
        facc1[2] += (float(128 * iacc1[2] + res1[2]) - cs0) * dx0;
        facc1[3] += (float(128 * iacc1[3] + res1[3]) - cs1) * dx1;
    }

    const int col_base0 = (nt0 << 4);
    const int col_base1 = (nt1 << 4);
    const int r_lo = g;
    const int r_hi = g + 8;

    if constexpr (!FusedSk1) {
        float* p_ks = part_out + size_t(ks) * M * N;
        if (m_col0 < M) {
            p_ks[size_t(m_col0) * N + col_base0 + r_lo] = facc0[0];
            p_ks[size_t(m_col0) * N + col_base0 + r_hi] = facc0[2];
            p_ks[size_t(m_col0) * N + col_base1 + r_lo] = facc1[0];
            p_ks[size_t(m_col0) * N + col_base1 + r_hi] = facc1[2];
        }
        if (m_col1 < M) {
            p_ks[size_t(m_col1) * N + col_base0 + r_lo] = facc0[1];
            p_ks[size_t(m_col1) * N + col_base0 + r_hi] = facc0[3];
            p_ks[size_t(m_col1) * N + col_base1 + r_lo] = facc1[1];
            p_ks[size_t(m_col1) * N + col_base1 + r_hi] = facc1[3];
        }
    } else {
        // Pre-Hadamard unit * fitq_srow scaling!
        const float sc0_lo = unit * srow[col_base0 + r_lo];
        const float sc0_hi = unit * srow[col_base0 + r_hi];
        const float sc1_lo = unit * srow[col_base1 + r_lo];
        const float sc1_hi = unit * srow[col_base1 + r_hi];

        const int local_c0 = (warp << 5);
        const int local_c1 = local_c0 + 16;
        const int r0 = 2 * t;
        const int r1 = 2 * t + 1;

        sm_epi[r0][local_c0 + r_lo] = facc0[0] * sc0_lo;
        sm_epi[r0][local_c0 + r_hi] = facc0[2] * sc0_hi;
        sm_epi[r0][local_c1 + r_lo] = facc1[0] * sc1_lo;
        sm_epi[r0][local_c1 + r_hi] = facc1[2] * sc1_hi;

        sm_epi[r1][local_c0 + r_lo] = facc0[1] * sc0_lo;
        sm_epi[r1][local_c0 + r_hi] = facc0[3] * sc0_hi;
        sm_epi[r1][local_c1 + r_lo] = facc1[1] * sc1_lo;
        sm_epi[r1][local_c1 + r_hi] = facc1[3] * sc1_hi;
        __syncthreads();

        // 4 warps transform up to 8 token rows (2 rows per warp)
        const int n128_base = n_blk << 7;
        for (int rw = warp; rw < 8; rw += 4) {
            if (m0 + rw < M) {
                fwht128_warp(sm_epi[rw], lane);
                OutT* y_row = y_out + size_t(m0 + rw) * ldy + n128_base;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = 4 * lane + i;
                    const float v = sm_epi[rw][c] * (FITQ2_HAD_SCALE * __half2float(svh[n128_base + c]));
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        y_row[c] = __float2bfloat16(v);
                    } else {
                        y_row[c] = v;
                    }
                }
            }
        }
    }
#endif
}

template <typename OutT>
static __global__ void k_fitq2_linear_sk_epilogue(
    const float* __restrict__ part_in,  // [sk, M, N]
    const __half* __restrict__ svh,
    const float* __restrict__ srow,
    OutT* __restrict__ y_out,
    int M, int N, int ldy, float unit, int sk) {
    // grid = (N / 128, M), block = 32
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int c0 = nb << 7;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + 4 * lane + i;
        float s = 0.f;
        for (int ks = 0; ks < sk; ++ks) {
            s += part_in[(size_t(ks) * M + m) * N + c];
        }
        // Pre-Hadamard unit * fitq_srow scaling!
        sm[4 * lane + i] = s * (unit * srow[c]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    OutT* y_row = y_out + size_t(m) * ldy + c0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lc = 4 * lane + i;
        const float v = sm[lc] * (FITQ2_HAD_SCALE * __half2float(svh[c0 + lc]));
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            y_row[lc] = __float2bfloat16(v);
        } else {
            y_row[lc] = v;
        }
    }
}

#if defined(__HIPCC__)
static constexpr int kMoeRows = 64;

// The HIP path assigns two lanes to one output. Each lane decodes four
// neighbouring tiles of the 128-element block, with no CUDA MMA emulation.
template<int Code>
__device__ __forceinline__ void fitq2_wave_mv(
    const uint32_t* __restrict__ trellis, const int8_t* __restrict__ xq,
    const float* __restrict__ dx, const int32_t* __restrict__ xs,
    float* __restrict__ part, int N, int K, int sk, int runtime_code) {
    const int code = Code ? Code : runtime_code;
    const auto info = fitq2::kCodeTable[fitq2::code_index_from_id(code)];
    const int kb_per = ((K >> 7) + sk - 1) / sk;
    const int kb0 = blockIdx.z * kb_per;
    const int kb1 = min(kb0 + kb_per, K >> 7);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kMoeRows + (threadIdx.x >> 5) * 16 + (lane & 15);
    const int slice = lane >> 4;
    const int tile_n = row >> 4;
    const int tiles_n = N >> 4;
    float acc = 0;
    float centre = float(info.centre_x2) * 0.5f;
#if defined(__gfx1030__)
    centre -= 128.f;
#endif
    for (int kb = kb0; kb < kb1; ++kb) {
        int hi = 0, lo = 0;
        #pragma unroll 2
        for (int j = 0; j < 4; ++j) {
            const int kt = (kb << 3) + slice * 4 + j;
            const auto* tile = trellis + (size_t(kt) * tiles_n + tile_n) * info.words_u32;
            const auto* xp = reinterpret_cast<const uint32_t*>(xq + kb * 256 + slice * 64 + j * 16);
            uint32_t a[4];
            fitq2::decode_row_by_id(code, tile, row & 15, a);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
#if defined(__gfx1030__)
                hi = __builtin_amdgcn_sdot4(a[i] ^ 0x80808080u, xp[i], hi, false);
                lo = __builtin_amdgcn_sdot4(a[i] ^ 0x80808080u, xp[i+32], lo, false);
#elif defined(__HIP_DEVICE_COMPILE__)
                hi = __builtin_amdgcn_sudot4(false, a[i], true, xp[i], hi, false);
                lo = __builtin_amdgcn_sudot4(false, a[i], true, xp[i+32], lo, false);
#endif
            }
        }
        int dot = hi * 128 + lo;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        acc += (float(dot) - centre * float(xs[kb])) * dx[kb];
    }
    if (!slice) part[row] = acc;
}

template<int Code>
static __global__ void k_fitq2_wave_mv(
    const uint32_t* trellis, const int8_t* xq, const float* dx, const int32_t* xs,
    float* part, int M, int N, int K, int sk, int code) {
    const int m = blockIdx.y;
    fitq2_wave_mv<Code>(trellis, xq + 2 * size_t(m) * K, dx + m * (K >> 7), xs + m * (K >> 7),
        part + (size_t(blockIdx.z) * M + m) * N, N, K, sk, code);
}
#else
static constexpr int kMoeRows = 128;
#endif

// Required workspace bytes for fitq2_gemm_* at batch M, input K, output N, split sk:
static inline size_t fitq2_gemm_scratch_bytes(int M, int N, int K, int sk) {
    const int nb_k = K >> 7;
    const size_t xq_b = (2 * size_t(M) * K + 255u) & ~size_t(255u);
    const size_t dx_b = (size_t(M) * nb_k * sizeof(float) + 255u) & ~size_t(255u);
    const size_t xs_b = (size_t(M) * nb_k * sizeof(int32_t) + 255u) & ~size_t(255u);
    const size_t pt_b = (sk > 1
#if defined(__HIPCC__)
        || M == 1
#endif
    ) ? ((size_t(sk) * M * N * sizeof(float) + 255u) & ~size_t(255u)) : 0u;
    return xq_b + dx_b + xs_b + pt_b;
}

template <typename OutT>
static inline cudaError_t fitq2_gemm_impl(
    const uint8_t* d_pack,
    int code_id,
    const __nv_bfloat16* d_x,
    OutT* d_y,
    int M, int N, int K,
    int sk,
    uint8_t* d_scratch,
    cudaStream_t s,
    int ldy = -1) {
    if (M <= 0) return cudaSuccess;
    const int out_stride = (ldy > 0) ? ldy : N;
    const int code_idx = fitq2::code_index_from_id(code_id);
    if (code_idx < 0 || (N & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    const auto info = fitq2::kCodeTable[code_idx];
    const size_t tb = trellis_bytes_from_idx(code_idx, size_t(N), size_t(K));

    const uint32_t* d_trel = reinterpret_cast<const uint32_t*>(d_pack);
    const __half* d_suh = reinterpret_cast<const __half*>(d_pack + tb);
    const __half* d_svh = reinterpret_cast<const __half*>(d_pack + tb + 2u * size_t(K));
    const float* d_srow = reinterpret_cast<const float*>(d_pack + tb + 2u * size_t(K + N));

    const int nb_k = K >> 7;
    if (sk < 1) sk = 1;
    if (sk > nb_k) sk = nb_k;

    const size_t xq_b = (2 * size_t(M) * K + 255u) & ~size_t(255u);
    const size_t dx_b = (size_t(M) * nb_k * sizeof(float) + 255u) & ~size_t(255u);
    const size_t xs_b = (size_t(M) * nb_k * sizeof(int32_t) + 255u) & ~size_t(255u);

    int8_t* d_xq = reinterpret_cast<int8_t*>(d_scratch);
    float* d_dx = reinterpret_cast<float*>(d_scratch + xq_b);
    int32_t* d_xs = reinterpret_cast<int32_t*>(d_scratch + xq_b + dx_b);
    float* d_part = reinterpret_cast<float*>(d_scratch + xq_b + dx_b + xs_b);

    k_fitq2_xrot_q8<<<dim3(nb_k, M), 32, 0, s>>>(d_x, d_suh, d_xq, d_dx, d_xs, M, K);

    const float centre = 0.5f * float(info.centre_x2);
    const float unit = fitq2::bits_to_f32(info.unit_bits);
    const dim3 grid_m(N >> 7, (M + 7) >> 3, sk);

#if defined(__HIPCC__)
    if (M == 1) {
        const dim3 mv_grid(N / kMoeRows, M, sk);
        auto launch = [&]<int Code>() {
            k_fitq2_wave_mv<Code><<<mv_grid, 128, 0, s>>>(d_trel, d_xq, d_dx, d_xs, d_part, M, N, K, sk, code_id);
        };
        switch (code_id) {
            case fitq2::CODE_FQ4: launch.template operator()<fitq2::CODE_FQ4>(); break;
            case fitq2::CODE_FQ4P5: launch.template operator()<fitq2::CODE_FQ4P5>(); break;
            case fitq2::CODE_FQ5: launch.template operator()<fitq2::CODE_FQ5>(); break;
            case fitq2::CODE_FQ5P5: launch.template operator()<fitq2::CODE_FQ5P5>(); break;
            case fitq2::CODE_FQ6: launch.template operator()<fitq2::CODE_FQ6>(); break;
            case fitq2::CODE_PLAIN8: launch.template operator()<fitq2::CODE_PLAIN8>(); break;
            default: launch.template operator()<0>(); break;
        }
        k_fitq2_linear_sk_epilogue<OutT><<<dim3(N >> 7, M), 32, 0, s>>>(
            d_part, d_svh, d_srow, d_y, M, N, out_stride, unit, sk);
        return cudaGetLastError();
    }
#endif
    if (sk == 1) {
        k_fitq2_linear_imma<OutT, true><<<grid_m, 128, 0, s>>>(
            d_trel, d_svh, d_srow, d_xq, d_dx, d_xs, nullptr, d_y,
            M, N, K, out_stride, code_id, info.words_u32, centre, unit, 1);
    } else {
        k_fitq2_linear_imma<OutT, false><<<grid_m, 128, 0, s>>>(
            d_trel, d_svh, d_srow, d_xq, d_dx, d_xs, d_part, nullptr,
            M, N, K, out_stride, code_id, info.words_u32, centre, unit, sk);
        k_fitq2_linear_sk_epilogue<OutT><<<dim3(N >> 7, M), 32, 0, s>>>(
            d_part, d_svh, d_srow, d_y, M, N, out_stride, unit, sk);
    }
    return cudaGetLastError();
}

static inline cudaError_t fitq2_gemm_bf16(
    const uint8_t* d_pack, int code_id, const __nv_bfloat16* d_x, __nv_bfloat16* d_y,
    int M, int N, int K, int sk, uint8_t* d_scratch, cudaStream_t s, int ldy = -1) {
    return fitq2_gemm_impl<__nv_bfloat16>(d_pack, code_id, d_x, d_y, M, N, K, sk, d_scratch, s, ldy);
}

static inline cudaError_t fitq2_gemm_f32(
    const uint8_t* d_pack, int code_id, const __nv_bfloat16* d_x, float* d_y,
    int M, int N, int K, int sk, uint8_t* d_scratch, cudaStream_t s, int ldy = -1) {
    return fitq2_gemm_impl<float>(d_pack, code_id, d_x, d_y, M, N, K, sk, d_scratch, s, ldy);
}

// ============================================================================
// 3. Grouped Multi-Rate FITQ 2.0 Routed Experts + Dynamic LRU Pool Miss Support
// ============================================================================

struct Fitq2ExpertMeta {
    const uint8_t* w1[512];   // device pointer to w1 trellis (nullptr when evicted from VRAM pool!)
    const uint8_t* w2[512];   // device pointer to w2 trellis
    int32_t code_id1[512];    // w1 .fitq code_id
    int32_t code_id2[512];    // w2 .fitq code_id
};

static __global__ void k_fitq2_moe_prep_w1(
    const __nv_bfloat16* __restrict__ x_in,  // [T, K1]
    const int32_t* __restrict__ ids,         // [T * topk]
    const int32_t* __restrict__ sub_pairs,   // optional [n_run]
    const Fitq2ExpertMeta* __restrict__ meta,
    const __half* __restrict__ suh1_all,     // [512, K1]
    int8_t* __restrict__ xq1,                // [n_run, K1]
    float* __restrict__ dx1,                 // [n_run, K1/128]
    int32_t* __restrict__ xsum1,             // [n_run, K1/128]
    int topk, int K1) {
    // grid = (K1 / 128, n_run), block = 32
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int s = blockIdx.y;
    const int p = sub_pairs ? sub_pairs[s] : s;
    const int e = ids[p];
    if (e < 0 || e >= 512 || meta->w1[e] == nullptr) return;

    const int tok = p / topk;
    const int lane = threadIdx.x;
    const int k0 = kb << 7;
    const __nv_bfloat16* xt = x_in + size_t(tok) * K1 + k0;
    const __half* sh = suh1_all + size_t(e) * K1 + k0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = 4 * lane + i;
        sm[c] = __bfloat162float(xt[c]) * __half2float(sh[c]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    const float v0 = sm[4 * lane + 0] * FITQ2_HAD_SCALE;
    const float v1 = sm[4 * lane + 1] * FITQ2_HAD_SCALE;
    const float v2 = sm[4 * lane + 2] * FITQ2_HAD_SCALE;
    const float v3 = sm[4 * lane + 3] * FITQ2_HAD_SCALE;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float dx = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;

    int32_t lsum = pack_activation(xq1 + 2 * (size_t(s) * K1 + k0), lane, v0, v1, v2, v3, inv);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    if (lane == 0) {
        const int nb = K1 >> 7;
        dx1[s * nb + kb] = dx * (1.f / 128.f);
        xsum1[s * nb + kb] = lsum;
    }
}

template <bool IsW2>
static __global__ void __launch_bounds__(128) k_fitq2_moe_imma_1pair(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ sub_pairs,
    const Fitq2ExpertMeta* __restrict__ meta,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx_arr,
    const int32_t* __restrict__ xsum_arr,
    float* __restrict__ part_out,  // [n_run, sk, N]
    int N, int K, int sk) {
    // grid = (N / 128, n_run, sk), block = 128 (4 warps, 32 output cols per warp)
    const int n_blk = blockIdx.x;
    const int s = blockIdx.y;
    const int ks = blockIdx.z;
    const int p = sub_pairs ? sub_pairs[s] : s;
    const int e = ids[p];
    if (e < 0 || e >= 512) return;
    const uint8_t* w_base = IsW2 ? meta->w2[e] : meta->w1[e];
    if (w_base == nullptr) return;

    const int code_id = IsW2 ? meta->code_id2[e] : meta->code_id1[e];
    const int code_idx = fitq2::code_index_from_id(code_id);
    if (code_idx < 0) return;
#if defined(__HIPCC__)
    const int offset = s * (K >> 7);
    auto run = [&]<int Code>() {
        fitq2_wave_mv<Code>(reinterpret_cast<const uint32_t*>(w_base), xq + 2 * size_t(s) * K,
            dx_arr + offset, xsum_arr + offset, part_out + (size_t(s) * sk + ks) * N, N, K, sk, code_id);
    };
    switch (code_id) {
        case fitq2::CODE_FQ1P5: run.template operator()<fitq2::CODE_FQ1P5>(); break;
        case fitq2::CODE_FQ1P75: run.template operator()<fitq2::CODE_FQ1P75>(); break;
        case fitq2::CODE_FQ2: run.template operator()<fitq2::CODE_FQ2>(); break;
        case fitq2::CODE_FQ2P5: run.template operator()<fitq2::CODE_FQ2P5>(); break;
        case fitq2::CODE_FQ3: run.template operator()<fitq2::CODE_FQ3>(); break;
        case fitq2::CODE_FQ3P5: run.template operator()<fitq2::CODE_FQ3P5>(); break;
        case fitq2::CODE_FQ4: run.template operator()<fitq2::CODE_FQ4>(); break;
        default: run.template operator()<0>(); break;
    }
#else
    const auto info = fitq2::kCodeTable[code_idx];
    const uint32_t W_words = info.words_u32;
    const float centre = 0.5f * float(info.centre_x2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int nb_k = K >> 7;
    const int kb_per = (nb_k + sk - 1) / sk;
    const int kb0 = ks * kb_per;
    const int kb1 = (kb0 + kb_per < nb_k) ? (kb0 + kb_per) : nb_k;

    const int nt_total = N >> 4;
    const int nt0 = (n_blk << 3) + (warp << 1);
    const int nt1 = nt0 + 1;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(w_base);
    const int8_t* xq_s = xq + 2 * size_t(s) * K;

    float facc0_lo = 0.f, facc0_hi = 0.f;
    float facc1_lo = 0.f, facc1_hi = 0.f;

    for (int kb = kb0; kb < kb1; ++kb) {
        int32_t iacc0[4] = {0, 0, 0, 0};
        int32_t iacc1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int kt0 = (kb << 3) + (pair << 1);
            const int kt1 = kt0 + 1;

            uint32_t b[2] = {0u, 0u};
            // Adjacent MMA columns process high and residual bytes in one instruction.
            if (g < 2) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(xq_s + (kb << 8) + (g << 7) + pair * 32);
                b[0] = xp[t];
                b[1] = xp[4 + t];
            }

            uint32_t a0[4];
            warp_decode_a_k32(
                code_id,
                trellis + (size_t(kt0) * nt_total + nt0) * W_words,
                trellis + (size_t(kt1) * nt_total + nt0) * W_words,
                lane, a0);
            mma_u8_s8_m16n8k32(iacc0, a0, b);

            uint32_t a1[4];
            warp_decode_a_k32(
                code_id,
                trellis + (size_t(kt0) * nt_total + nt1) * W_words,
                trellis + (size_t(kt1) * nt_total + nt1) * W_words,
                lane, a1);
            mma_u8_s8_m16n8k32(iacc1, a1, b);
        }

        if (t == 0) {
            const float dx = dx_arr[s * nb_k + kb];
            const float cs = centre * float(xsum_arr[s * nb_k + kb]);
            facc0_lo += (float(128 * iacc0[0] + iacc0[1]) - cs) * dx;
            facc0_hi += (float(128 * iacc0[2] + iacc0[3]) - cs) * dx;
            facc1_lo += (float(128 * iacc1[0] + iacc1[1]) - cs) * dx;
            facc1_hi += (float(128 * iacc1[2] + iacc1[3]) - cs) * dx;
        }
    }

    if (t == 0) {
        float* dst = part_out + (size_t(s) * sk + ks) * N;
        dst[(nt0 << 4) + g]     = facc0_lo;
        dst[(nt0 << 4) + g + 8] = facc0_hi;
        dst[(nt1 << 4) + g]     = facc1_lo;
        dst[(nt1 << 4) + g + 8] = facc1_hi;
    }
#endif
}

// Fused w1 epilogue (unit1 * srow1 -> fwht128 -> * svh1) + clamped_relu2(16) + w2 prep (* suh2 -> fwht128 -> int8 quantize)
static __global__ void k_fitq2_moe_mid_act(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ sub_pairs,
    const Fitq2ExpertMeta* __restrict__ meta,
    const float* __restrict__ part1,      // [n_run, sk1, N1]
    const __half* __restrict__ svh1_all,  // [512, N1]
    const float* __restrict__ srow1_all,  // [512, N1]
    const __half* __restrict__ suh2_all,  // [512, N1]
    int8_t* __restrict__ xq2,             // [n_run, N1]
    float* __restrict__ dx2,              // [n_run, N1/128]
    int32_t* __restrict__ xsum2,          // [n_run, N1/128]
    int N1, int sk1, float relu2_cap) {
    // grid = (N1 / 128, n_run), block = 32
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int s = blockIdx.y;
    const int p = sub_pairs ? sub_pairs[s] : s;
    const int e = ids[p];
    if (e < 0 || e >= 512 || meta->w1[e] == nullptr) return;

    const int code_idx1 = fitq2::code_index_from_id(meta->code_id1[e]);
    if (code_idx1 < 0) return;
    const float unit1 = fitq2::bits_to_f32(fitq2::kCodeTable[code_idx1].unit_bits);

    const int lane = threadIdx.x;
    const int c0 = nb << 7;
    const float* sr1 = srow1_all + size_t(e) * N1 + c0;
    const __half* sv1 = svh1_all + size_t(e) * N1 + c0;
    const __half* su2 = suh2_all + size_t(e) * N1 + c0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lc = 4 * lane + i;
        float acc = 0.f;
        for (int ks = 0; ks < sk1; ++ks) {
            acc += part1[(size_t(s) * sk1 + ks) * N1 + c0 + lc];
        }
        // Pre-Hadamard unit1 * srow1 scaling!
        sm[lc] = acc * (unit1 * sr1[lc]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    // Apply post-Hadamard svh1, clamped_relu2(cap), and w2 pre-Hadamard suh2 in registers -> sm
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lc = 4 * lane + i;
        const float u = sm[lc] * (FITQ2_HAD_SCALE * __half2float(sv1[lc]));
        const float act = clamped_relu2(u, relu2_cap);
        sm[lc] = __bfloat162float(__float2bfloat16(act)) * __half2float(su2[lc]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    const float v0 = sm[4 * lane + 0] * FITQ2_HAD_SCALE;
    const float v1 = sm[4 * lane + 1] * FITQ2_HAD_SCALE;
    const float v2 = sm[4 * lane + 2] * FITQ2_HAD_SCALE;
    const float v3 = sm[4 * lane + 3] * FITQ2_HAD_SCALE;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float dx = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;

    int32_t lsum = pack_activation(xq2 + 2 * (size_t(s) * N1 + c0), lane, v0, v1, v2, v3, inv);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    if (lane == 0) {
        const int nb_total = N1 >> 7;
        dx2[s * nb_total + nb] = dx * (1.f / 128.f);
        xsum2[s * nb_total + nb] = lsum;
    }
}

static __global__ void k_fitq2_moe_w2_epilogue(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ sub_pairs,
    const Fitq2ExpertMeta* __restrict__ meta,
    const float* __restrict__ part2,      // [n_run, sk2, N2]
    const __half* __restrict__ svh2_all,  // [512, N2]
    const float* __restrict__ srow2_all,  // [512, N2]
    float* __restrict__ pair_y,           // [n_run, N2]
    int N2, int sk2) {
    // grid = (N2 / 128, n_run), block = 32
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int s = blockIdx.y;
    const int p = sub_pairs ? sub_pairs[s] : s;
    const int e = ids[p];
    const int lane = threadIdx.x;
    const int c0 = nb << 7;
    float* dst = pair_y + size_t(s) * N2 + c0;

    if (e < 0 || e >= 512 || meta->w2[e] == nullptr) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[4 * lane + i] = 0.f;
        return;
    }
    const int code_idx2 = fitq2::code_index_from_id(meta->code_id2[e]);
    if (code_idx2 < 0) return;
    const float unit2 = fitq2::bits_to_f32(fitq2::kCodeTable[code_idx2].unit_bits);

    const float* sr2 = srow2_all + size_t(e) * N2 + c0;
    const __half* sv2 = svh2_all + size_t(e) * N2 + c0;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lc = 4 * lane + i;
        float acc = 0.f;
        for (int ks = 0; ks < sk2; ++ks) {
            acc += part2[(size_t(s) * sk2 + ks) * N2 + c0 + lc];
        }
        // Pre-Hadamard unit2 * srow2 scaling!
        sm[lc] = acc * (unit2 * sr2[lc]);
    }
    __syncwarp();
    fwht128_warp(sm, lane);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int lc = 4 * lane + i;
        dst[lc] = sm[lc] * (FITQ2_HAD_SCALE * __half2float(sv2[lc]));
    }
}

// Deterministic reduction (zero float atomics!) for full route and cache-miss subset add
static __global__ void k_fitq2_moe_reduce_full(
    const float* __restrict__ pair_y,  // [T * topk, N2]
    const float* __restrict__ weights, // [T * topk]
    __nv_bfloat16* __restrict__ y_out, // [T, N2]
    int T, int topk, int N2) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (col >= N2 || tok >= T) return;
    float acc = 0.f;
    const int p0 = tok * topk;
    for (int k = 0; k < topk; ++k) {
        acc += weights[p0 + k] * pair_y[size_t(p0 + k) * N2 + col];
    }
    y_out[size_t(tok) * N2 + col] = __float2bfloat16(acc);
}

static __global__ void k_fitq2_moe_reduce_sub(
    const float* __restrict__ pair_y,    // [n_sub, N2]
    const int32_t* __restrict__ sub_pairs,
    const float* __restrict__ weights,   // [T * topk]
    __nv_bfloat16* __restrict__ y_out,   // [T, N2] (in-place +=)
    int T, int topk, int n_sub, int N2) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (col >= N2 || tok >= T) return;
    float add = 0.f;
    bool hit = false;
    for (int s = 0; s < n_sub; ++s) {
        const int p = sub_pairs[s];
        if (p / topk == tok) {
            add += weights[p] * pair_y[size_t(s) * N2 + col];
            hit = true;
        }
    }
    if (hit) {
        const float prev = __bfloat162float(y_out[size_t(tok) * N2 + col]);
        y_out[size_t(tok) * N2 + col] = __float2bfloat16(prev + add);
    }
}

static inline size_t fitq2_moe_scratch_bytes(int max_pairs, int K1 = 768, int N1 = 4096, int sk1 = 2, int sk2 = 4) {
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    return al(2 * size_t(max_pairs) * K1) +
           al(size_t(max_pairs) * (K1 >> 7) * sizeof(float)) +
           al(size_t(max_pairs) * (K1 >> 7) * sizeof(int32_t)) +
           al(size_t(max_pairs) * sk1 * N1 * sizeof(float)) +
           al(2 * size_t(max_pairs) * N1) +
           al(size_t(max_pairs) * (N1 >> 7) * sizeof(float)) +
           al(size_t(max_pairs) * (N1 >> 7) * sizeof(int32_t)) +
           al(size_t(max_pairs) * sk2 * K1 * sizeof(float)) +
           al(size_t(max_pairs) * K1 * sizeof(float));
}

static inline cudaError_t fitq2_grouped_run(
    const __nv_bfloat16* d_x,
    const int32_t* d_ids,
    const float* d_weights,
    int T, int topk,
    const Fitq2ExpertMeta* d_meta,
    const __half* d_suh1, const __half* d_svh1, const float* d_srow1,
    const __half* d_suh2, const __half* d_svh2, const float* d_srow2,
    const int32_t* d_sub_pairs,  // nullptr for full pass; [n_sub] for subset fill
    int n_sub,
    __nv_bfloat16* d_y,
    uint8_t* d_scratch,
    cudaStream_t s,
    int K1 = 768, int N1 = 4096, float relu2_cap = 16.0f) {
    const int n_run = d_sub_pairs ? n_sub : (T * topk);
    if (T <= 0 || topk <= 0 || n_run <= 0) return cudaSuccess;

    const int sk1 = 2;
    const int sk2 = 4;
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };

    uint8_t* cur = d_scratch;
    int8_t* d_xq1 = reinterpret_cast<int8_t*>(cur); cur += al(2 * size_t(n_run) * K1);
    float* d_dx1 = reinterpret_cast<float*>(cur);   cur += al(size_t(n_run) * (K1 >> 7) * sizeof(float));
    int32_t* d_xs1 = reinterpret_cast<int32_t*>(cur); cur += al(size_t(n_run) * (K1 >> 7) * sizeof(int32_t));
    float* d_part1 = reinterpret_cast<float*>(cur); cur += al(size_t(n_run) * sk1 * N1 * sizeof(float));
    int8_t* d_xq2 = reinterpret_cast<int8_t*>(cur); cur += al(2 * size_t(n_run) * N1);
    float* d_dx2 = reinterpret_cast<float*>(cur);   cur += al(size_t(n_run) * (N1 >> 7) * sizeof(float));
    int32_t* d_xs2 = reinterpret_cast<int32_t*>(cur); cur += al(size_t(n_run) * (N1 >> 7) * sizeof(int32_t));
    float* d_part2 = reinterpret_cast<float*>(cur); cur += al(size_t(n_run) * sk2 * K1 * sizeof(float));
    float* d_pair_y = reinterpret_cast<float*>(cur);

    k_fitq2_moe_prep_w1<<<dim3(K1 >> 7, n_run), 32, 0, s>>>(
        d_x, d_ids, d_sub_pairs, d_meta, d_suh1, d_xq1, d_dx1, d_xs1, topk, K1);

    k_fitq2_moe_imma_1pair<false><<<dim3(N1 / kMoeRows, n_run, sk1), 128, 0, s>>>(
        d_ids, d_sub_pairs, d_meta, d_xq1, d_dx1, d_xs1, d_part1, N1, K1, sk1);

    k_fitq2_moe_mid_act<<<dim3(N1 >> 7, n_run), 32, 0, s>>>(
        d_ids, d_sub_pairs, d_meta, d_part1, d_svh1, d_srow1, d_suh2,
        d_xq2, d_dx2, d_xs2, N1, sk1, relu2_cap);

    k_fitq2_moe_imma_1pair<true><<<dim3(K1 / kMoeRows, n_run, sk2), 128, 0, s>>>(
        d_ids, d_sub_pairs, d_meta, d_xq2, d_dx2, d_xs2, d_part2, K1, N1, sk2);

    k_fitq2_moe_w2_epilogue<<<dim3(K1 >> 7, n_run), 32, 0, s>>>(
        d_ids, d_sub_pairs, d_meta, d_part2, d_svh2, d_srow2, d_pair_y, K1, sk2);

    const dim3 rg((K1 + 255) / 256, T);
    if (!d_sub_pairs) {
        k_fitq2_moe_reduce_full<<<rg, 256, 0, s>>>(d_pair_y, d_weights, d_y, T, topk, K1);
    } else {
        k_fitq2_moe_reduce_sub<<<rg, 256, 0, s>>>(d_pair_y, d_sub_pairs, d_weights, d_y, T, topk, n_run, K1);
    }
    return cudaGetLastError();
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strata_fitq2
