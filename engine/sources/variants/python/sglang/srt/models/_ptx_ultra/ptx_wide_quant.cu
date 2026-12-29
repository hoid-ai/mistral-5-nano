// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// SM103a (Blackwell B300) Fused Wide-Residual Write+Read+RMSNorm + MXFP8 Swizzled Quantizer
// + Fast PTX ClampedReLU2 + MXFP8 Swizzled Quantizer.
// Eliminates BF16 `shared` HBM round-trip and fuses `_wide_step` + `_mx_small` into 1 PDL kernel.
// Zero spills, exact FP32 wide-residual math, exact layout_128x4 e8m0 scales.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace ptx_wq {

static constexpr int HIDDEN = 3072;

__device__ __forceinline__ float4 ld_cs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ uint16_t cvt_fp8x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
    return r;
}

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void mx_e8m0_from_amax(float amax, uint8_t& s_byte, float& inv) {
    int bits = __float_as_int(amax);
    int e0 = ((bits >> 23) & 0xFF) - 135;
    float thr = __int_as_float(((e0 + 135) << 23) | 0x600000);
    int e = e0 + (amax > thr ? 1 : 0);
    if (e < -127) e = -127;
    inv = __int_as_float((127 - e) << 23);
    s_byte = (uint8_t)(e + 127);
}

// OUT_MODE = 0: row-major Q [M, 3072] + layout_128x4 S [24*512] (for SGLang/FlashInfer Mxfp8SwizzledInput)
// OUT_MODE = 1: swizzled Q [24, M_TILE, 128] + layout_128x4 S [24*512] (for ptx_mxfp8_mlp_v4)
template<int OUT_MODE>
__global__ __launch_bounds__(384, 2)
void wide_residual_mxfp8_quant(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_scale,
    const float* __restrict__ retention,
    const float* __restrict__ read_weight,
    const __nv_bfloat16* __restrict__ norm_weight,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int m,
    int m_tile,
    int streams_row_stride,
    int update_row_stride,
    float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;      // 0..383 (12 warps)
    int col = tid * 8;          // 0, 8, ..., 3064
    int lane = tid & 31;
    int warp = tid >> 5;

    if constexpr (OUT_MODE == 1) {
        if (row >= m) {
            cudaGridDependencySynchronize();
            int kblk = col >> 7;
            int in_blk = col & 127;
            int swz = (((in_blk >> 4) ^ (row & 7)) << 4) + (in_blk & 15);
            *reinterpret_cast<uint2*>(q_out + ((int64_t)kblk * m_tile + row) * 128 + swz) = make_uint2(0u, 0u);
            if ((tid & 3) == 0) {
                int g = tid >> 2;
                int soff = (g >> 2) * 512 + (row & 31) * 16 + (row >> 5) * 4 + (g & 3);
                s_out[soff] = 0;
            }
            cudaTriggerProgrammaticLaunchCompletion();
            return;
        }
    }

    __shared__ float smem_sq[16];

    // Prefetch invariant weights/scales before PDL wait
    float ws0 = write_scale[0], ws1 = write_scale[1], ws2 = write_scale[2];
    float rt0 = retention[0],   rt1 = retention[1],   rt2 = retention[2];
    float rw0 = read_weight[0], rw1 = read_weight[1], rw2 = read_weight[2];

    uint4 nw_raw = *reinterpret_cast<const uint4*>(norm_weight + col);
    __nv_bfloat16 nw_bf[8];
    *reinterpret_cast<uint4*>(nw_bf) = nw_raw;
    float nw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) nw[j] = __bfloat162float(nw_bf[j]);

    cudaGridDependencySynchronize();

    uint4 u_raw = *reinterpret_cast<const uint4*>(update + (int64_t)row * update_row_stride + col);
    __nv_bfloat16 u_bf[8];
    *reinterpret_cast<uint4*>(u_bf) = u_raw;
    float u[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) u[j] = __bfloat162float(u_bf[j]);

    float* s_row = streams + (int64_t)row * streams_row_stride + col;
    float mix[8];

    // Stream 0
    {
        float4 a = ld_cs_f4(s_row);
        float4 b = ld_cs_f4(s_row + 4);
        a.x = fmaf(u[0], ws0, a.x * rt0); a.y = fmaf(u[1], ws0, a.y * rt0);
        a.z = fmaf(u[2], ws0, a.z * rt0); a.w = fmaf(u[3], ws0, a.w * rt0);
        b.x = fmaf(u[4], ws0, b.x * rt0); b.y = fmaf(u[5], ws0, b.y * rt0);
        b.z = fmaf(u[6], ws0, b.z * rt0); b.w = fmaf(u[7], ws0, b.w * rt0);
        st_cs_f4(s_row, a);
        st_cs_f4(s_row + 4, b);
        mix[0] = rw0 * a.x; mix[1] = rw0 * a.y; mix[2] = rw0 * a.z; mix[3] = rw0 * a.w;
        mix[4] = rw0 * b.x; mix[5] = rw0 * b.y; mix[6] = rw0 * b.z; mix[7] = rw0 * b.w;
    }
    // Stream 1
    {
        float* p = s_row + HIDDEN;
        float4 a = ld_cs_f4(p);
        float4 b = ld_cs_f4(p + 4);
        a.x = fmaf(u[0], ws1, a.x * rt1); a.y = fmaf(u[1], ws1, a.y * rt1);
        a.z = fmaf(u[2], ws1, a.z * rt1); a.w = fmaf(u[3], ws1, a.w * rt1);
        b.x = fmaf(u[4], ws1, b.x * rt1); b.y = fmaf(u[5], ws1, b.y * rt1);
        b.z = fmaf(u[6], ws1, b.z * rt1); b.w = fmaf(u[7], ws1, b.w * rt1);
        st_cs_f4(p, a);
        st_cs_f4(p + 4, b);
        mix[0] = fmaf(rw1, a.x, mix[0]); mix[1] = fmaf(rw1, a.y, mix[1]);
        mix[2] = fmaf(rw1, a.z, mix[2]); mix[3] = fmaf(rw1, a.w, mix[3]);
        mix[4] = fmaf(rw1, b.x, mix[4]); mix[5] = fmaf(rw1, b.y, mix[5]);
        mix[6] = fmaf(rw1, b.z, mix[6]); mix[7] = fmaf(rw1, b.w, mix[7]);
    }
    // Stream 2
    {
        float* p = s_row + 2 * HIDDEN;
        float4 a = ld_cs_f4(p);
        float4 b = ld_cs_f4(p + 4);
        a.x = fmaf(u[0], ws2, a.x * rt2); a.y = fmaf(u[1], ws2, a.y * rt2);
        a.z = fmaf(u[2], ws2, a.z * rt2); a.w = fmaf(u[3], ws2, a.w * rt2);
        b.x = fmaf(u[4], ws2, b.x * rt2); b.y = fmaf(u[5], ws2, b.y * rt2);
        b.z = fmaf(u[6], ws2, b.z * rt2); b.w = fmaf(u[7], ws2, b.w * rt2);
        st_cs_f4(p, a);
        st_cs_f4(p + 4, b);
        mix[0] = fmaf(rw2, a.x, mix[0]); mix[1] = fmaf(rw2, a.y, mix[1]);
        mix[2] = fmaf(rw2, a.z, mix[2]); mix[3] = fmaf(rw2, a.w, mix[3]);
        mix[4] = fmaf(rw2, b.x, mix[4]); mix[5] = fmaf(rw2, b.y, mix[5]);
        mix[6] = fmaf(rw2, b.z, mix[6]); mix[7] = fmaf(rw2, b.w, mix[7]);
    }

    // Match eager/Triton path: round read mix to BF16 before RMSNorm
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(__float2bfloat16(mix[j]));
        mix[j] = x;
        sq = fmaf(x, x, sq);
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 12) ? smem_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            float var = __fdiv_rn(v, (float)HIDDEN);
            smem_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    float rstd = smem_sq[0];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float y = __bfloat162float(__float2bfloat16(mix[j] * rstd * nw[j]));
        mix[j] = y;
        amax = fmaxf(amax, fabsf(y));
    }

    // 4-lane (32-element) MXFP8 group reduction within warp
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t s_byte;
    float inv;
    mx_e8m0_from_amax(amax, s_byte, inv);

    uint16_t p0 = cvt_fp8x2(mix[0] * inv, mix[1] * inv);
    uint16_t p1 = cvt_fp8x2(mix[2] * inv, mix[3] * inv);
    uint16_t p2 = cvt_fp8x2(mix[4] * inv, mix[5] * inv);
    uint16_t p3 = cvt_fp8x2(mix[6] * inv, mix[7] * inv);
    uint2 packed = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16),
                              (uint32_t)p2 | ((uint32_t)p3 << 16));

    if constexpr (OUT_MODE == 0) {
        *reinterpret_cast<uint2*>(q_out + (int64_t)row * HIDDEN + col) = packed;
    } else {
        int kblk = col >> 7;
        int in_blk = col & 127;
        int swz = (((in_blk >> 4) ^ (row & 7)) << 4) + (in_blk & 15);
        *reinterpret_cast<uint2*>(q_out + ((int64_t)kblk * m_tile + row) * 128 + swz) = packed;
    }

    if ((tid & 3) == 0) {
        int g = tid >> 2;  // 0..95
        int r_tile = row >> 7;
        int r_in = row & 127;
        int tile = r_tile * 24 + (g >> 2);
        int soff = tile * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + (g & 3);
        s_out[soff] = s_byte;
    }

    cudaTriggerProgrammaticLaunchCompletion();
}

// Fast PTX ClampedReLU2 + MXFP8 Swizzled Quantizer (replaces Triton _mx_small for down_proj)
// Supports K = 4096 (or any multiple of 1024). Grid: (m * (K / 1024)), Block: 128 (8 elems/thread).
__global__ __launch_bounds__(128, 4)
void act_mxfp8_quant(
    const __nv_bfloat16* __restrict__ h_in,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ s_out,
    int K,
    float limit,
    float invlim)
{
    int chunks_per_row = K >> 10;  // K / 1024
    int bid = blockIdx.x;
    int row = bid / chunks_per_row;
    int cchunk = bid - row * chunks_per_row;
    int tid = threadIdx.x;         // 0..127
    int col = cchunk * 1024 + tid * 8;

    cudaGridDependencySynchronize();

    uint4 raw = *reinterpret_cast<const uint4*>(h_in + (int64_t)row * K + col);
    __nv_bfloat16 bf[8];
    *reinterpret_cast<uint4*>(bf) = raw;

    float y[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(bf[j]);
        float v = limit * tanh_approx(x * invlim);
        v = __bfloat162float(__float2bfloat16(v));
        v = (v > 0.0f) ? v : 0.0f;
        float r = __bfloat162float(__float2bfloat16(v * v));
        y[j] = r;
        amax = fmaxf(amax, r); // r >= 0
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t s_byte;
    float inv;
    mx_e8m0_from_amax(amax, s_byte, inv);

    uint16_t p0 = cvt_fp8x2(y[0] * inv, y[1] * inv);
    uint16_t p1 = cvt_fp8x2(y[2] * inv, y[3] * inv);
    uint16_t p2 = cvt_fp8x2(y[4] * inv, y[5] * inv);
    uint16_t p3 = cvt_fp8x2(y[6] * inv, y[7] * inv);
    uint2 packed = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16),
                              (uint32_t)p2 | ((uint32_t)p3 << 16));
    *reinterpret_cast<uint2*>(q_out + (int64_t)row * K + col) = packed;

    if ((tid & 3) == 0) {
        int g = col >> 5;
        int n_col_blocks = K >> 7;
        int r_tile = row >> 7;
        int r_in = row & 127;
        int tile = r_tile * n_col_blocks + (g >> 2);
        int soff = tile * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + (g & 3);
        s_out[soff] = s_byte;
    }

    cudaTriggerProgrammaticLaunchCompletion();
}

extern "C" int ptx_wide_mxfp8_quant(
    float* streams, const __nv_bfloat16* update,
    const float* write_scale, const float* retention, const float* read_weight,
    const __nv_bfloat16* norm_weight,
    uint8_t* q_out, uint8_t* s_out,
    int m, int streams_row_stride, int update_row_stride,
    float eps, int out_mode, cudaStream_t stream)
{
    if (m <= 0) return -1;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.attrs = &attr;
    c.numAttrs = 1;
    c.stream = stream;
    c.blockDim = dim3(384);
    if (out_mode == 0) {
        c.gridDim = dim3(m);
        return (int)cudaLaunchKernelEx(&c, wide_residual_mxfp8_quant<0>,
            streams, update, write_scale, retention, read_weight, norm_weight,
            q_out, s_out, m, m, streams_row_stride, update_row_stride, eps);
    } else {
        if (m > 64) return -2;
        int m_tile = (m <= 8) ? 8 : (m <= 16) ? 16 : (m <= 32) ? 32 : 64;
        c.gridDim = dim3(m_tile);
        return (int)cudaLaunchKernelEx(&c, wide_residual_mxfp8_quant<1>,
            streams, update, write_scale, retention, read_weight, norm_weight,
            q_out, s_out, m, m_tile, streams_row_stride, update_row_stride, eps);
    }
}

extern "C" int ptx_act_mxfp8_quant(
    const __nv_bfloat16* h_in, uint8_t* q_out, uint8_t* s_out,
    int m, int K, float limit, cudaStream_t stream)
{
    if (m <= 0 || (K & 1023) != 0) return -1;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.attrs = &attr;
    c.numAttrs = 1;
    c.stream = stream;
    c.gridDim = dim3(m * (K >> 10));
    c.blockDim = dim3(128);
    return (int)cudaLaunchKernelEx(&c, act_mxfp8_quant, h_in, q_out, s_out, K, limit, 1.0f / limit);
}

} // namespace ptx_wq
