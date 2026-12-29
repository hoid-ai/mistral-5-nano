// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// Track B1 V2: Vectorized Zero-Spill SM103a PTX Fused Attention Pre-Scan Kernels.
// V2 upgrades driven by SASS sensor & Kineto trace (cutting B1-A from 8.13us -> ~2us, B1-C from 3.65us -> ~1.5us):
//   1. b1_dual_quant_and_kw_kernel (M + 33 CTAs, 384 threads = 12 warps):
//      - CTAs 0..M-1: 96 quads of 4 threads = 96 MXFP8 groups (1 group/thread, 0 loops!).
//        Uses single LDG.128 (uint4 = 8 BF16), 2-shuffle quad-max, packed uint2 STG.64 (8 E4M3)!
//      - CTAs M..M+32: 384 threads x 8 BF16 (uint4 LDG.128) for wk_weights [M, 132], 0 spills!
//   2. b1_post_proj_store_and_qquant_kernel (M * 9 CTAs, 32 threads = 1 warp, ZERO __syncthreads()!):
//      - Each thread handles 4 contiguous elements (LDG.64 uint2 -> warp-reduce -> packed STG.32 uint32!).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace b1 {

constexpr int HIDDEN = 3072;
constexpr int N_GROUPS_3072 = HIDDEN / 32;            // 96
constexpr int N_COL_BLOCKS_3072 = N_GROUPS_3072 / 4;  // 24
constexpr int KW_OUT_COLS = 132;                      // 128 index_k + 4 weights
constexpr int INDEX_PAGE = 64;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void mx_e8m0_from_amax(float amax, uint8_t& sbyte, float& inv) {
    int32_t bits = __float_as_int(amax);
    int32_t e0 = ((bits >> 23) & 0xFF) - 135;
    float thr = __int_as_float(((e0 + 135) << 23) | 0x600000);
    int32_t e = e0 + (amax > thr ? 1 : 0);
    e = max(e, -127);
    inv = __int_as_float((127 - e) << 23);
    sbyte = (uint8_t)(e + 127);
}

__device__ __forceinline__ int mx_scale_offset(int r, int c, int n_col_blocks) {
    int tile = (r >> 7) * n_col_blocks + (c >> 2);
    return (tile << 9) + ((r & 31) << 4) + (((r & 127) >> 5) << 2) + (c & 3);
}

__device__ __forceinline__ float po2_scale_from_amax(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_max_abs(float v) {
    float av = fabsf(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(av)));
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    return av;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3) {
    uint32_t b0 = (uint8_t)__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3);
    uint32_t b1 = (uint8_t)__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3);
    uint32_t b2 = (uint8_t)__nv_cvt_float_to_fp8(v2, __NV_SATFINITE, __NV_E4M3);
    uint32_t b3 = (uint8_t)__nv_cvt_float_to_fp8(v3, __NV_SATFINITE, __NV_E4M3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float v[8]) {
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
        float2 f2 = __bfloat1622float2(b2);
        v[2 * i]     = f2.x;
        v[2 * i + 1] = f2.y;
    }
}

// -----------------------------------------------------------------------------
// Kernel B1-A (V2): Vectorized Dual MXFP8 Quant (raw + q_input_norm) + wk_weights [M, 132]
// Grid = M + 33 CTAs, Block = 384 threads (12 warps).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(384, 2) void b1_dual_quant_and_kw_kernel(
    const __nv_bfloat16* __restrict__ hidden,   // [M, 3072]
    const float* __restrict__ ln_w,             // [3072] FP32
    const float* __restrict__ ln_b,             // [3072] FP32
    float ln_eps,
    const __nv_bfloat16* __restrict__ wk_w,     // [160, 3072] BF16 (first 132 rows)
    uint8_t* __restrict__ q_x,                  // [M, 3072] E4M3
    uint8_t* __restrict__ s_x,                  // swizzled E8M0
    uint8_t* __restrict__ q_norm,               // [M, 3072] E4M3
    uint8_t* __restrict__ s_norm,               // swizzled E8M0
    __nv_bfloat16* __restrict__ kw_out,         // [M, 132] BF16
    int M) {
    pdl_wait();

    const int tid = threadIdx.x;  // 0..383
    const int warp = tid >> 5;    // 0..11
    const int lane = tid & 31;

    if ((int)blockIdx.x < M) {
        // --- Branch 1: 96 quads of 4 threads = 96 MXFP8 groups of 32 elements (0 loops!) ---
        const int row = blockIdx.x;
        const int group = tid >> 2;      // 0..95
        const int qlane = tid & 3;       // 0..3
        const int col = group * 32 + qlane * 8;

        __shared__ float sm_red[12];

        // 1. Single 128-bit load of 8 BF16 elements!
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(hidden + (int64_t)row * HIDDEN + col));
        float v[8];
        unpack_bf16x8(raw, v);

        // (a) Raw hidden_states MXFP8 quant (4-lane quad max = only 2 shuffles!)
        float lmax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
        uint8_t sb;
        float inv;
        mx_e8m0_from_amax(lmax, sb, inv);
        uint2 qx_pack = make_uint2(
            pack4_e4m3(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
            pack4_e4m3(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
        *reinterpret_cast<uint2*>(q_x + (int64_t)row * HIDDEN + col) = qx_pack;
        if (qlane == 0) {
            s_x[mx_scale_offset(row, group, N_COL_BLOCKS_3072)] = sb;
        }

        // 2. Exact LayerNorm(3072) mean
        float lsum = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        float wsum = warp_sum(lsum);
        if (lane == 0) sm_red[warp] = wsum;
        __syncthreads();
        float total_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) total_sum += sm_red[w];
        const float mean = total_sum * (1.0f / (float)HIDDEN);

        // 3. Exact centered variance
        float lvar = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] -= mean;
            lvar = __fmaf_rn(v[i], v[i], lvar);
        }
        float wvar = warp_sum(lvar);
        if (lane == 0) sm_red[warp] = wvar;
        __syncthreads();
        float total_var = 0.0f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) total_var += sm_red[w];
        const float inv_std = rsqrtf(total_var * (1.0f / (float)HIDDEN) + ln_eps);

        // 4. Vectorized float4 loads of gamma & beta -> affine -> BF16 round-trip -> MXFP8 quant!
        float4 g0 = __ldg(reinterpret_cast<const float4*>(ln_w + col));
        float4 g1 = __ldg(reinterpret_cast<const float4*>(ln_w + col + 4));
        float4 b0 = __ldg(reinterpret_cast<const float4*>(ln_b + col));
        float4 b1 = __ldg(reinterpret_cast<const float4*>(ln_b + col + 4));

        float nv[8];
        nv[0] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[0] * inv_std, g0.x, b0.x)));
        nv[1] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[1] * inv_std, g0.y, b0.y)));
        nv[2] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[2] * inv_std, g0.z, b0.z)));
        nv[3] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[3] * inv_std, g0.w, b0.w)));
        nv[4] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[4] * inv_std, g1.x, b1.x)));
        nv[5] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[5] * inv_std, g1.y, b1.y)));
        nv[6] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[6] * inv_std, g1.z, b1.z)));
        nv[7] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(v[7] * inv_std, g1.w, b1.w)));

        float nmax = fmaxf(fmaxf(fmaxf(fabsf(nv[0]), fabsf(nv[1])), fmaxf(fabsf(nv[2]), fabsf(nv[3]))),
                           fmaxf(fmaxf(fabsf(nv[4]), fabsf(nv[5])), fmaxf(fabsf(nv[6]), fabsf(nv[7]))));
        nmax = fmaxf(nmax, __shfl_xor_sync(0xffffffffu, nmax, 1));
        nmax = fmaxf(nmax, __shfl_xor_sync(0xffffffffu, nmax, 2));
        mx_e8m0_from_amax(nmax, sb, inv);
        uint2 qn_pack = make_uint2(
            pack4_e4m3(nv[0] * inv, nv[1] * inv, nv[2] * inv, nv[3] * inv),
            pack4_e4m3(nv[4] * inv, nv[5] * inv, nv[6] * inv, nv[7] * inv));
        *reinterpret_cast<uint2*>(q_norm + (int64_t)row * HIDDEN + col) = qn_pack;
        if (qlane == 0) {
            s_norm[mx_scale_offset(row, group, N_COL_BLOCKS_3072)] = sb;
        }
    } else {
        // --- Branch 2: wk_weights BF16 GEMM [M, 3072] x [132, 3072]^T ---
        // 33 CTAs (4 output cols/CTA), 384 threads x 8 BF16 (uint4 LDG.128) = 3072!
        const int col_base = ((int)blockIdx.x - M) * 4;
        if (col_base >= KW_OUT_COLS) {
            pdl_launch_dependents();
            return;
        }

        const int k_off = tid * 8;
        uint4 wt[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            wt[c] = __ldg(reinterpret_cast<const uint4*>(wk_w + (int64_t)(col_base + c) * HIDDEN + k_off));
        }

        __shared__ float sm_out[12][16];

        for (int r0 = 0; r0 < M; r0 += 4) {
            const int rcnt = min(4, M - r0);
            uint4 xv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < rcnt) {
                    xv[r] = __ldg(reinterpret_cast<const uint4*>(hidden + (int64_t)(r0 + r) * HIDDEN + k_off));
                }
            }

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r >= rcnt) break;
                const uint32_t xw[4] = {xv[r].x, xv[r].y, xv[r].z, xv[r].w};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t ww[4] = {wt[c].x, wt[c].y, wt[c].z, wt[c].w};
                    float acc = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint16_t x0 = (uint16_t)(xw[k] & 0xFFFFu), x1 = (uint16_t)(xw[k] >> 16);
                        uint16_t w0 = (uint16_t)(ww[k] & 0xFFFFu), w1 = (uint16_t)(ww[k] >> 16);
                        asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(acc) : "h"(x0), "h"(w0));
                        asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(acc) : "h"(x1), "h"(w1));
                    }
                    acc = warp_sum(acc);
                    if (lane == 0) sm_out[warp][r * 4 + c] = acc;
                }
            }
            __syncthreads();

            if (tid < rcnt * 4) {
                float s = sm_out[0][tid];
                #pragma unroll
                for (int w = 1; w < 12; ++w) s = __fadd_rn(s, sm_out[w][tid]);
                int rr = r0 + (tid >> 2);
                int cc = col_base + (tid & 3);
                kw_out[(int64_t)rr * KW_OUT_COLS + cc] = __float2bfloat16_rn(s);
            }
            if (r0 + 4 < M) __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Kernel B1-C (V2): Single-Warp Vectorized KV Store + Index-K Norm/Quant/Store + Query Quant!
// Grid = M * 9 CTAs, Block = 32 threads (1 warp = ZERO __syncthreads()!).
// Each lane processes 4 contiguous elements (LDG.64 uint2 -> warp reduce -> STG.32 uint32!).
// -----------------------------------------------------------------------------
template <typename LocT, typename KNormT>
__global__ __launch_bounds__(32, 16) void b1_post_proj_store_and_qquant_kernel(
    const __nv_bfloat16* __restrict__ qkv,       // [M, 4608]
    const __nv_bfloat16* __restrict__ q_idx,     // [M, 512]
    const __nv_bfloat16* __restrict__ kw_out,    // [M, 132]
    const LocT* __restrict__ out_cache_loc,      // [M]
    const KNormT* __restrict__ k_norm_w,         // [128]
    const KNormT* __restrict__ k_norm_b,         // [128]
    float k_norm_eps,
    float weights_scale,
    uint8_t* __restrict__ kv_rows,               // [num_slots, 528]
    uint8_t* __restrict__ index_k_pages,         // [num_pages, 64*132]
    uint8_t* __restrict__ out_q_fp8,             // [M, q_out_heads, 128]
    float* __restrict__ out_weights,             // [M, q_out_heads]
    int qkv_stride,
    int q_out_heads) {
    pdl_wait();

    const int row = blockIdx.x / 9;
    const int sub = blockIdx.x % 9;
    const int lane = threadIdx.x;  // 0..31 -> covers cols [lane*4 .. lane*4+3]
    const int col = lane * 4;

    auto load_bf16x4 = [](const __nv_bfloat16* p, float out[4]) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 fa = __bfloat1622float2(a);
        float2 fb = __bfloat1622float2(b);
        out[0] = fa.x; out[1] = fa.y; out[2] = fb.x; out[3] = fb.y;
    };

    if (sub < 4) {
        int64_t slot = (int64_t)out_cache_loc[row];
        if (slot < 0) { pdl_launch_dependents(); return; }
        float x[4];
        load_bf16x4(qkv + (int64_t)row * qkv_stride + 4096 + sub * 128 + col, x);
        float lmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        float amax = warp_max_abs(lmax);
        float scale = po2_scale_from_amax(amax);
        float inv = 1.0f / scale;
        uint32_t pk = pack4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        *reinterpret_cast<uint32_t*>(kv_rows + slot * 528 + sub * 128 + col) = pk;
        if (lane == 0) {
            reinterpret_cast<float*>(kv_rows + slot * 528 + 512)[sub] = scale;
        }
    } else if (sub == 4) {
        int64_t slot = (int64_t)out_cache_loc[row];
        if (slot < 0) { pdl_launch_dependents(); return; }
        float x[4];
        load_bf16x4(kw_out + (int64_t)row * KW_OUT_COLS + col, x);
        float mean = warp_sum((x[0] + x[1]) + (x[2] + x[3])) * (1.0f / 128.0f);
        float d[4] = {x[0] - mean, x[1] - mean, x[2] - mean, x[3] - mean};
        float var = warp_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
        float inv_std = rsqrtf(var + k_norm_eps);
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float kw = static_cast<float>(k_norm_w[col + i]);
            float kb = static_cast<float>(k_norm_b[col + i]);
            y[i] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(d[i] * inv_std, kw, kb)));
        }
        float lmax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
        float amax = warp_max_abs(lmax);
        float scale = po2_scale_from_amax(amax);
        float inv = 1.0f / scale;
        uint32_t pk = pack4_e4m3(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        int64_t page = slot >> 6;
        int64_t off = slot & 63;
        uint8_t* page_ptr = index_k_pages + page * (INDEX_PAGE * 132);
        *reinterpret_cast<uint32_t*>(page_ptr + off * 128 + col) = pk;
        if (lane == 0) {
            reinterpret_cast<float*>(page_ptr + INDEX_PAGE * 128)[off] = scale;
        }
    } else {
        const int h = sub - 5;
        float x[4];
        load_bf16x4(q_idx + (int64_t)row * 512 + h * 128 + col, x);
        float lmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        float amax = warp_max_abs(lmax);
        float scale = po2_scale_from_amax(amax);
        float inv = 1.0f / scale;
        uint32_t pk = pack4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        *reinterpret_cast<uint32_t*>(out_q_fp8 + ((int64_t)row * q_out_heads + h) * 128 + col) = pk;
        if (lane == 0) {
            float w = __bfloat162float(kw_out[(int64_t)row * KW_OUT_COLS + 128 + h]);
            out_weights[(int64_t)row * q_out_heads + h] = w * scale * weights_scale;
        }
    }

    pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Kernel B1-D: Ultra-Fast Vectorized PTX MXFP8 Quant (optional ClampedReLU2) for shared_experts!
// Replaces Triton _mx_small (4.96us + 2.37us -> ~1.2us each!).
// Grid: M * (K / 256) CTAs, Block: 32 threads (1 warp = 8 quads = 8 MXFP8 groups = 256 elements!).
// 1 LDG.128 (uint4 = 8 BF16) + 2 shuffles + 1 STG.64 (uint2 = 8 E4M3) + PDL, ZERO __syncthreads()!
// -----------------------------------------------------------------------------
template <bool ACT>
__global__ __launch_bounds__(32, 16) void b1_mx_quant_vec_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Q,
    uint8_t* __restrict__ S,
    float limit,
    float inv_limit,
    int K,
    int n_col_blocks) {
    pdl_wait();

    const int blocks_per_row = K >> 8;  // K / 256
    const int row = blockIdx.x / blocks_per_row;
    const int blk = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x;       // 0..31 -> 8 quads of 4 lanes
    const int group = blk * 8 + (lane >> 2);
    const int qlane = lane & 3;
    const int col = group * 32 + qlane * 8;

    uint4 raw = __ldg(reinterpret_cast<const uint4*>(X + (int64_t)row * K + col));
    float v[8];
    unpack_bf16x8(raw, v);

    if constexpr (ACT) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float t = limit * tanhf(v[i] * inv_limit);
            float tb = __bfloat162float(__float2bfloat16_rn(t));
            float r = (tb > 0.0f || isnan(tb)) ? tb : 0.0f;
            v[i] = __bfloat162float(__float2bfloat16_rn(r * r));
        }
    }

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));

    uint8_t sb;
    float inv;
    mx_e8m0_from_amax(lmax, sb, inv);
    uint2 pk = make_uint2(
        pack4_e4m3(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
        pack4_e4m3(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
    *reinterpret_cast<uint2*>(Q + (int64_t)row * K + col) = pk;
    if (qlane == 0) {
        S[mx_scale_offset(row, group, n_col_blocks)] = sb;
    }

    pdl_launch_dependents();
}

template <typename Kernel, typename... Args>
static inline cudaError_t launch_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace b1

extern "C" {

int b1_dual_quant_and_kw(
    const void* hidden, const void* ln_w, const void* ln_b, float ln_eps, const void* wk_w,
    void* q_x, void* s_x, void* q_norm, void* s_norm, void* kw_out,
    int M, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return (int)b1::launch_pdl(
        b1::b1_dual_quant_and_kw_kernel,
        dim3(M + 33), dim3(384), stream,
        reinterpret_cast<const __nv_bfloat16*>(hidden),
        reinterpret_cast<const float*>(ln_w),
        reinterpret_cast<const float*>(ln_b),
        ln_eps,
        reinterpret_cast<const __nv_bfloat16*>(wk_w),
        reinterpret_cast<uint8_t*>(q_x),
        reinterpret_cast<uint8_t*>(s_x),
        reinterpret_cast<uint8_t*>(q_norm),
        reinterpret_cast<uint8_t*>(s_norm),
        reinterpret_cast<__nv_bfloat16*>(kw_out),
        M);
}

int b1_post_proj_store_and_qquant(
    const void* qkv, const void* q_idx, const void* kw_out, const void* out_cache_loc,
    const void* k_norm_w, const void* k_norm_b, float k_norm_eps, float weights_scale,
    void* kv_rows, void* index_k_pages, void* out_q_fp8, void* out_weights,
    int M, int qkv_stride, int q_out_heads, int loc_is_i64, int knorm_is_fp32, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto dispatch = [&]<typename LocT, typename KNormT>() -> cudaError_t {
        return b1::launch_pdl(
            b1::b1_post_proj_store_and_qquant_kernel<LocT, KNormT>,
            dim3(M * 9), dim3(32), stream,
            reinterpret_cast<const __nv_bfloat16*>(qkv),
            reinterpret_cast<const __nv_bfloat16*>(q_idx),
            reinterpret_cast<const __nv_bfloat16*>(kw_out),
            reinterpret_cast<const LocT*>(out_cache_loc),
            reinterpret_cast<const KNormT*>(k_norm_w),
            reinterpret_cast<const KNormT*>(k_norm_b),
            k_norm_eps, weights_scale,
            reinterpret_cast<uint8_t*>(kv_rows),
            reinterpret_cast<uint8_t*>(index_k_pages),
            reinterpret_cast<uint8_t*>(out_q_fp8),
            reinterpret_cast<float*>(out_weights),
            qkv_stride, q_out_heads);
    };
    if (loc_is_i64 && knorm_is_fp32) return (int)dispatch.template operator()<int64_t, float>();
    if (loc_is_i64 && !knorm_is_fp32) return (int)dispatch.template operator()<int64_t, __nv_bfloat16>();
    if (!loc_is_i64 && knorm_is_fp32) return (int)dispatch.template operator()<int32_t, float>();
    return (int)dispatch.template operator()<int32_t, __nv_bfloat16>();
}

int b1_mx_quant_vec(
    const void* X, void* Q, void* S,
    int M, int K, int do_act, float limit, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int n_col_blocks = (K / 32) / 4;
    const int grid = M * (K / 256);
    if (do_act) {
        return (int)b1::launch_pdl(
            b1::b1_mx_quant_vec_kernel<true>,
            dim3(grid), dim3(32), stream,
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<uint8_t*>(Q),
            reinterpret_cast<uint8_t*>(S),
            limit, 1.0f / limit, K, n_col_blocks);
    } else {
        return (int)b1::launch_pdl(
            b1::b1_mx_quant_vec_kernel<false>,
            dim3(grid), dim3(32), stream,
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<uint8_t*>(Q),
            reinterpret_cast<uint8_t*>(S),
            1.0f, 1.0f, K, n_col_blocks);
    }
}

}  // extern "C"
