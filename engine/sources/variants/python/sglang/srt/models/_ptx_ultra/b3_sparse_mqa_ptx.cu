// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// Track B3 V3: SM103a PTX Split-KV FP8 Sparse MQA Attention + Fused MXFP8 Swizzled Quant.
// V3 upgrades:
//   1. Hardware `cvt.rn.f16x2.e4m3x2` on V global load -> FP16 SMEM + `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`
//      (eliminates 32 scalar LDS.U8 + 16 bit-packs + 16 cvts per 32-token tile!).
//   2. Hardware `ldmatrix.sync.aligned.m8n8.x4.shared.b16` for P[16, 16] A-fragments.
//   3. BLOCK_N = 32 KV tokens, up to MAX_SPLITS = 64, 0/0 spills.
//   4. Also exports standalone `b3_sparse_mqa_merge_quant` entry point (compatible with Triton split output!).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace b3 {

constexpr int HQ = 16;
constexpr int HEAD_DIM = 256;
constexpr int FP8_ROW_BYTES = 528;
constexpr int MAX_SPLITS = 64;
constexpr int N_COL_BLOCKS_4096 = 32;
constexpr float LOGE2 = 0.6931471805599453f;
constexpr float PV_PRESCALE = 16.0f;
constexpr float PV_INV_PRESCALE = 1.0f / 16.0f;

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

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t x) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t b2_u32) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b2_u32);
    float2 f2 = __bfloat1622float2(b2);
    __half2 h2 = __float22half2_rn(f2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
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

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// -----------------------------------------------------------------------------
// Kernel 1 (V3): BLOCK_N = 32, FP16 MMA + ldmatrix.x4.trans for V and ldmatrix.x4 for P.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void b3_sparse_mqa_split_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ KV,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_lens,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    int seq_kv,
    int index_topk,
    int q_stride_tok,
    int q_stride_head,
    int indices_stride_tok,
    float sm_scale_log2,
    int num_splits) {
    pdl_wait();

    const int row = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int row_topk = (topk_lens != nullptr) ? min(topk_lens[row], index_topk) : index_topk;
    const int per_split = (row_topk + num_splits - 1) / num_splits;
    const int split_start = split_id * per_split;
    const int split_end = min(split_start + per_split, row_topk);

    if (split_start >= split_end) {
        if (tid < HQ) {
            mid_lse[((int64_t)row * HQ + tid) * num_splits + split_id] = -CUDART_INF_F;
        }
        pdl_launch_dependents();
        return;
    }

    const int d_base = warp * 32;
    const __nv_bfloat16* q_row_base = Q + (int64_t)row * q_stride_tok + d_base + t * 8;
    const uint4 qb_g0 = __ldg(reinterpret_cast<const uint4*>(q_row_base + (int64_t)g * q_stride_head));
    const uint4 qb_g8 = __ldg(reinterpret_cast<const uint4*>(q_row_base + (int64_t)(g + 8) * q_stride_head));

    const uint4 q_g0 = make_uint4(
        bf16x2_to_f16x2(qb_g0.x), bf16x2_to_f16x2(qb_g0.y),
        bf16x2_to_f16x2(qb_g0.z), bf16x2_to_f16x2(qb_g0.w));
    const uint4 q_g8 = make_uint4(
        bf16x2_to_f16x2(qb_g8.x), bf16x2_to_f16x2(qb_g8.y),
        bf16x2_to_f16x2(qb_g8.z), bf16x2_to_f16x2(qb_g8.w));

    // Padded strides (40 half = 80B, 16B aligned, avoids 32-bank stride-64B conflicts!)
    __shared__ int32_t sm_slot[32];
    __shared__ float4 sm_sc[32];
    __shared__ float sm_qk[8][16][32];                    // 16 KB
    __shared__ __align__(16) __half sm_p0[16][40];        // 1.28 KB
    __shared__ __align__(16) __half sm_p1[16][40];        // 1.28 KB
    __shared__ float sm_rescale[16];                      // 64 B
    __shared__ __align__(16) __half sm_v[8][32][40];      // 20.48 KB
    // Total SMEM = ~39.8 KB -> fits 5 CTAs/SM on B300 228KB SMEM!

    float e_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float e_sum[2] = {0.0f, 0.0f};

    float acc[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const int32_t* idx_ptr = indices + (int64_t)row * indices_stride_tok;
    const bool is_hi_group = (warp >= 4);

    // Precompute ldmatrix lane indices
    const int mat = lane >> 3;       // 0..3
    const int r_in_mat = lane & 7;   // 0..7
    // For P[16, 16] ldmatrix.x4:
    //   mat=0: row 0..7, col 0..7;  mat=1: row 8..15, col 0..7
    //   mat=2: row 0..7, col 8..15; mat=3: row 8..15, col 8..15
    const int p_ldm_row = ((mat & 1) << 3) + r_in_mat;
    const int p_ldm_col_off = (mat >> 1) << 3;
    // For V[16, 16] ldmatrix.x4.trans (2 N-tiles at once):
    //   mat=0: tok 0..7, dim +0..7;  mat=1: tok 8..15, dim +0..7
    //   mat=2: tok 0..7, dim +8..15; mat=3: tok 8..15, dim +8..15
    const int v_ldm_tok_off = ((mat & 1) << 3) + r_in_mat;
    const int v_ldm_dim_off = (mat >> 1) << 3;

    for (int n0 = split_start; n0 < split_end; n0 += 32) {
        if (warp == 0) {
            int pos = n0 + lane;
            int32_t sl = (pos < split_end) ? __ldg(idx_ptr + pos) : -1;
            bool ok = (sl >= 0) && (sl < seq_kv);
            sm_slot[lane] = ok ? sl : -1;
            sm_sc[lane] = ok ? __ldg(reinterpret_cast<const float4*>(KV + (int64_t)sl * FP8_ROW_BYTES + 512))
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        // Load V[0..31, d_base..d_base+31] (E4M3) -> convert via hardware cvt.f16x2 -> store FP16 to sm_v[warp]!
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int v_tok = half * 16 + (lane >> 1);
            const int v_off = (lane & 1) << 4;
            const int32_t v_sl = sm_slot[v_tok];
            uint4 v16 = (v_sl >= 0)
                            ? __ldg(reinterpret_cast<const uint4*>(KV + (int64_t)v_sl * FP8_ROW_BYTES + 256 + d_base + v_off))
                            : make_uint4(0u, 0u, 0u, 0u);
            uint4 h0 = make_uint4(
                e4m3x2_to_f16x2((uint16_t)(v16.x & 0xFFFFu)),
                e4m3x2_to_f16x2((uint16_t)(v16.x >> 16)),
                e4m3x2_to_f16x2((uint16_t)(v16.y & 0xFFFFu)),
                e4m3x2_to_f16x2((uint16_t)(v16.y >> 16)));
            uint4 h1 = make_uint4(
                e4m3x2_to_f16x2((uint16_t)(v16.z & 0xFFFFu)),
                e4m3x2_to_f16x2((uint16_t)(v16.z >> 16)),
                e4m3x2_to_f16x2((uint16_t)(v16.w & 0xFFFFu)),
                e4m3x2_to_f16x2((uint16_t)(v16.w >> 16)));
            *reinterpret_cast<uint4*>(&sm_v[warp][v_tok][v_off])     = h0;
            *reinterpret_cast<uint4*>(&sm_v[warp][v_tok][v_off + 8]) = h1;
        }

        // QK dot: 4 N-tiles of 8 tokens
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const int k_tok = nb * 8 + g;
            const int32_t k_sl = sm_slot[k_tok];
            uint2 k8 = (k_sl >= 0)
                           ? __ldg(reinterpret_cast<const uint2*>(KV + (int64_t)k_sl * FP8_ROW_BYTES + d_base + t * 8))
                           : make_uint2(0u, 0u);
            uint32_t kh0 = e4m3x2_to_f16x2((uint16_t)(k8.x & 0xFFFFu));
            uint32_t kh1 = e4m3x2_to_f16x2((uint16_t)(k8.x >> 16));
            uint32_t kh2 = e4m3x2_to_f16x2((uint16_t)(k8.y & 0xFFFFu));
            uint32_t kh3 = e4m3x2_to_f16x2((uint16_t)(k8.y >> 16));

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(q_g0.x), "r"(q_g8.x), "r"(q_g0.y), "r"(q_g8.y), "r"(kh0), "r"(kh1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(q_g0.z), "r"(q_g8.z), "r"(q_g0.w), "r"(q_g8.w), "r"(kh2), "r"(kh3));

            const int c0 = nb * 8 + 2 * t;
            const int c1 = c0 + 1;
            const float sk_c0 = is_hi_group ? sm_sc[c0].y : sm_sc[c0].x;
            const float sk_c1 = is_hi_group ? sm_sc[c1].y : sm_sc[c1].x;
            sm_qk[warp][g][c0]     = d0 * sk_c0;
            sm_qk[warp][g][c1]     = d1 * sk_c1;
            sm_qk[warp][g + 8][c0] = d2 * sk_c0;
            sm_qk[warp][g + 8][c1] = d3 * sk_c1;
        }
        __syncthreads();

        // Online Softmax across 32 tokens (warp w handles 2 heads)
        {
            const bool tok_valid = (sm_slot[lane] >= 0);
            const float4 sc = sm_sc[lane];
            const float sv0_pre = sc.z * PV_PRESCALE;
            const float sv1_pre = sc.w * PV_PRESCALE;

            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int h = warp * 2 + hi;
                float qk_val = -CUDART_INF_F;
                if (tok_valid) {
                    float s0 = sm_qk[0][h][lane] + sm_qk[1][h][lane] +
                               sm_qk[2][h][lane] + sm_qk[3][h][lane];
                    float s1 = sm_qk[4][h][lane] + sm_qk[5][h][lane] +
                               sm_qk[6][h][lane] + sm_qk[7][h][lane];
                    qk_val = (s0 + s1) * sm_scale_log2;
                }
                float tmax = qk_val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                float n_e_max = fmaxf(tmax, e_max[hi]);
                float safe_max = (n_e_max == -CUDART_INF_F) ? 0.0f : n_e_max;
                float re_scale = (e_max[hi] == -CUDART_INF_F) ? 0.0f : exp2f(e_max[hi] - safe_max);
                float p = tok_valid ? exp2f(qk_val - safe_max) : 0.0f;

                float psum = p;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    psum += __shfl_xor_sync(0xffffffffu, psum, off);
                }
                e_sum[hi] = e_sum[hi] * re_scale + psum;
                e_max[hi] = n_e_max;

                if (lane == 0) sm_rescale[h] = re_scale;
                sm_p0[h][lane] = __float2half_rn(p * sv0_pre);
                sm_p1[h][lane] = __float2half_rn(p * sv1_pre);
            }
        }
        __syncthreads();

        // PV dot using hardware ldmatrix.x4 (P) and ldmatrix.x4.trans (V)!
        const float rs0 = sm_rescale[g];
        const float rs8 = sm_rescale[g + 8];
        const __half (*sm_p)[40] = is_hi_group ? sm_p1 : sm_p0;

        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            acc[nb][0] *= rs0; acc[nb][1] *= rs0;
            acc[nb][2] *= rs8; acc[nb][3] *= rs8;
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int tk = ks * 16;
            uint32_t p_a0, p_a1, p_a2, p_a3;
            ldmatrix_x4(p_a0, p_a1, p_a2, p_a3, &sm_p[p_ldm_row][tk + p_ldm_col_off]);

            // Pair 0: nb=0 (dims 0..7) and nb=1 (dims 8..15) in ONE ldmatrix.x4.trans!
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sm_v[warp][tk + v_ldm_tok_off][v_ldm_dim_off]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                : "r"(p_a0), "r"(p_a1), "r"(p_a2), "r"(p_a3), "r"(vb0), "r"(vb1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                : "r"(p_a0), "r"(p_a1), "r"(p_a2), "r"(p_a3), "r"(vb2), "r"(vb3));

            // Pair 1: nb=2 (dims 16..23) and nb=3 (dims 24..31) in ONE ldmatrix.x4.trans!
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sm_v[warp][tk + v_ldm_tok_off][16 + v_ldm_dim_off]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
                : "r"(p_a0), "r"(p_a1), "r"(p_a2), "r"(p_a3), "r"(vb0), "r"(vb1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
                : "r"(p_a0), "r"(p_a1), "r"(p_a2), "r"(p_a3), "r"(vb2), "r"(vb3));
        }
        if (n0 + 32 < split_end) __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 2 + hi;
            bool has_valid = (e_sum[hi] > 0.0f);
            sm_rescale[h] = has_valid ? (PV_INV_PRESCALE / e_sum[hi]) : 0.0f;
            float lse_val = has_valid ? (e_max[hi] + log2f(e_sum[hi])) * LOGE2 : -CUDART_INF_F;
            mid_lse[((int64_t)row * HQ + h) * num_splits + split_id] = lse_val;
        }
    }
    __syncthreads();

    const float inv_s0 = sm_rescale[g];
    const float inv_s8 = sm_rescale[g + 8];
    float* mo_base = mid_out + (((int64_t)row * HQ) * num_splits + split_id) * HEAD_DIM + d_base;
    const int64_t head_stride = (int64_t)num_splits * HEAD_DIM;

    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        const int col = nb * 8 + 2 * t;
        *reinterpret_cast<float2*>(mo_base + (int64_t)g * head_stride + col) =
            make_float2(acc[nb][0] * inv_s0, acc[nb][1] * inv_s0);
        *reinterpret_cast<float2*>(mo_base + (int64_t)(g + 8) * head_stride + col) =
            make_float2(acc[nb][2] * inv_s8, acc[nb][3] * inv_s8);
    }

    pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3) {
    uint32_t b0 = (uint8_t)__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3);
    uint32_t b1 = (uint8_t)__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3);
    uint32_t b2 = (uint8_t)__nv_cvt_float_to_fp8(v2, __NV_SATFINITE, __NV_E4M3);
    uint32_t b3 = (uint8_t)__nv_cvt_float_to_fp8(v3, __NV_SATFINITE, __NV_E4M3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// -----------------------------------------------------------------------------
// Kernel 2 (V4): 8-Warp Split-S Vectorized float4 (LDG.128) Merge + Fused MXFP8 Swizzled Quant!
// Grid: (M, 16, 2) -> 128 CTAs at M=4, 256 threads = 8 warps/CTA.
// Each warp loads ALL 128 dims as 32 x float4 (LDG.128) for num_splits/8 splits (only 8 LDG.128 at s=64!).
// Warp 0 reduces 8 warps, BF16-rounds, 8-lane max (3 shuffles = 32 elements), packs uint32 STG.32!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void b3_sparse_mqa_merge_quant_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_mx_q,
    uint8_t* __restrict__ out_mx_s,
    int num_splits) {
    pdl_wait();

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int dv_tile = blockIdx.z;       // 0 -> dims 0..127, 1 -> dims 128..255
    const int tid = threadIdx.x;          // 0..255
    const int warp = tid >> 5;            // 0..7
    const int lane = tid & 31;            // 0..31 -> float4 at d_base + lane*4
    const int d4 = dv_tile * 128 + lane * 4;

    __shared__ float sm_w[MAX_SPLITS];
    __shared__ float sm_inv_sum;
    __shared__ float4 sm_acc[8][32];      // 4 KB SMEM

    const float* lse_ptr = mid_lse + ((int64_t)row * HQ + h) * num_splits;

    if (warp == 0) {
        float l0 = (lane < num_splits) ? __ldg(lse_ptr + lane) : -CUDART_INF_F;
        float l1 = (lane + 32 < num_splits) ? __ldg(lse_ptr + lane + 32) : -CUDART_INF_F;
        float mlse = fmaxf(l0, l1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mlse = fmaxf(mlse, __shfl_xor_sync(0xffffffffu, mlse, off));
        }
        float w0 = (lane < num_splits && l0 > -1e30f && mlse > -1e30f) ? expf(l0 - mlse) : 0.0f;
        float w1 = (lane + 32 < num_splits && l1 > -1e30f && mlse > -1e30f) ? expf(l1 - mlse) : 0.0f;
        float sw = w0 + w1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sw += __shfl_xor_sync(0xffffffffu, sw, off);
        }
        if (lane < num_splits) sm_w[lane] = w0;
        if (lane + 32 < num_splits) sm_w[lane + 32] = w1;
        if (lane == 0) sm_inv_sum = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
    }
    __syncthreads();

    const float inv_sum = sm_inv_sum;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (inv_sum > 0.0f) {
        const float* mo_base = mid_out + ((int64_t)row * HQ + h) * num_splits * HEAD_DIM + d4;
        // Each warp processes num_splits / 8 splits via coalesced 128-bit float4 loads!
        for (int s = warp; s < num_splits; s += 8) {
            float ws = sm_w[s];
            if (ws > 0.0f) {
                float4 m = __ldg(reinterpret_cast<const float4*>(mo_base + (int64_t)s * HEAD_DIM));
                acc.x = __fmaf_rn(ws, m.x, acc.x);
                acc.y = __fmaf_rn(ws, m.y, acc.y);
                acc.z = __fmaf_rn(ws, m.z, acc.z);
                acc.w = __fmaf_rn(ws, m.w, acc.w);
            }
        }
    }
    sm_acc[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        float4 tot = sm_acc[0][lane];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float4 p = sm_acc[w][lane];
            tot.x += p.x; tot.y += p.y; tot.z += p.z; tot.w += p.w;
        }
        tot.x *= inv_sum; tot.y *= inv_sum; tot.z *= inv_sum; tot.w *= inv_sum;

        __nv_bfloat16 b0 = __float2bfloat16_rn(tot.x);
        __nv_bfloat16 b1 = __float2bfloat16_rn(tot.y);
        __nv_bfloat16 b2 = __float2bfloat16_rn(tot.z);
        __nv_bfloat16 b3 = __float2bfloat16_rn(tot.w);

        if (out_bf16 != nullptr) {
            __nv_bfloat162 p0 = __halves2bfloat162(b0, b1);
            __nv_bfloat162 p1 = __halves2bfloat162(b2, b3);
            uint2 pk_bf = make_uint2(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1));
            *reinterpret_cast<uint2*>(out_bf16 + ((int64_t)row * HQ + h) * HEAD_DIM + d4) = pk_bf;
        }
        if (out_mx_q != nullptr) {
            float v0 = __bfloat162float(b0);
            float v1 = __bfloat162float(b1);
            float v2 = __bfloat162float(b2);
            float v3 = __bfloat162float(b3);
            // 8 contiguous lanes x 4 elements = 32 elements = 1 exact MXFP8 group (only 3 shuffles!)
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint8_t sb;
            float inv;
            mx_e8m0_from_amax(amax, sb, inv);
            uint32_t pk = pack4_e4m3(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
            *reinterpret_cast<uint32_t*>(out_mx_q + (int64_t)row * 4096 + h * HEAD_DIM + d4) = pk;
            if ((lane & 7) == 0) {
                int g_in_h = dv_tile * 4 + (lane >> 3);
                out_mx_s[mx_scale_offset(row, h * 8 + g_in_h, N_COL_BLOCKS_4096)] = sb;
            }
        }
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

}  // namespace b3

extern "C" {

int b3_sparse_mqa_merge_quant(
    const void* mid_out,
    const void* mid_lse,
    void* out_bf16,
    void* out_mx_q,
    void* out_mx_s,
    int M,
    int num_splits,
    void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return (int)b3::launch_pdl(
        b3::b3_sparse_mqa_merge_quant_kernel,
        dim3(M, b3::HQ, 2), dim3(256), stream,
        reinterpret_cast<const float*>(mid_out),
        reinterpret_cast<const float*>(mid_lse),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        reinterpret_cast<uint8_t*>(out_mx_q),
        reinterpret_cast<uint8_t*>(out_mx_s),
        num_splits);
}

int b3_sparse_mqa_fp8(
    const void* Q,
    const void* KV,
    const void* indices,
    const void* topk_lens,
    void* mid_out,
    void* mid_lse,
    void* out_bf16,
    void* out_mx_q,
    void* out_mx_s,
    int M,
    int seq_kv,
    int index_topk,
    int q_stride_tok,
    int q_stride_head,
    int indices_stride_tok,
    float sm_scale,
    int num_splits,
    void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (num_splits <= 0) {
        if (M <= 4) num_splits = 64;
        else if (M <= 8) num_splits = 32;
        else if (M <= 16) num_splits = 16;
        else num_splits = 8;
    }
    if (num_splits > b3::MAX_SPLITS) num_splits = b3::MAX_SPLITS;
    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;

    cudaError_t err = b3::launch_pdl(
        b3::b3_sparse_mqa_split_kernel,
        dim3(M, num_splits), dim3(256), stream,
        reinterpret_cast<const __nv_bfloat16*>(Q),
        reinterpret_cast<const uint8_t*>(KV),
        reinterpret_cast<const int32_t*>(indices),
        reinterpret_cast<const int32_t*>(topk_lens),
        reinterpret_cast<float*>(mid_out),
        reinterpret_cast<float*>(mid_lse),
        seq_kv, index_topk, q_stride_tok, q_stride_head, indices_stride_tok,
        sm_scale_log2, num_splits);
    if (err != cudaSuccess) return (int)err;

    return b3_sparse_mqa_merge_quant(mid_out, mid_lse, out_bf16, out_mx_q, out_mx_s, M, num_splits, stream_ptr);
}

}  // extern "C"
