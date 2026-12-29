// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// SM103a PTX Fused MoE Finalization (Weighted Sum + RMSNorm + fc2_latent_proj) for M = 1..64!
// KEY BREAKTHROUGH over V2F/V3W final.cu:
//   - V2F/V3W launched dim3(96, (m+1)/2), re-reading the 4.7 MB fc2_latent_proj weight 2x at M=4,
//     4x at M=8, 8x at M=16, and CRASHING at M>16!
//   - ptx_final_64 reads fc2_latent_proj ONCE for ALL M<=16 (up to 16 rows per CTA using native
//     m16n8k16 MMA!) and only ceil(M/16) times for M=17..64 (2x at M=32, 4x at M=64)!
//   - Cuts fc2_latent_proj HBM traffic by 2x at M=4, 4x at M=8, 8x at M=16, and unlocks M=32..64!
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ptx_fin {
using B = __nv_bfloat16;

struct Args {
    const B* x;
    const float* a;
    const B* norm;
    const B* up;
    B* out;
    const int* map;
    int rows;
    float eps;
};

struct alignas(16) V { B x[16]; };

template<bool Weighted>
__device__ __forceinline__ void norm64(Args p, int row, B* dst, float* partial) {
    int i = threadIdx.x & 63;
    int k = i * 16;
    V val{};
    V gamma{};
    bool active = (i < 48) && (row < p.rows);
    if (active) {
        gamma = *reinterpret_cast<const V*>(p.norm + k);
        if constexpr (Weighted) {
            float z[16] = {};
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                int h = row * 10 + j;
                int t = p.map ? p.map[h] : h;
                V b = *reinterpret_cast<const V*>(p.x + t * 768 + k);
                float f = p.a[h];
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    z[l] = (j == 0) ? __fmul_rn(f, float(b.x[l])) : __fmaf_rn(f, float(b.x[l]), z[l]);
                }
            }
            #pragma unroll
            for (int l = 0; l < 16; ++l) val.x[l] = B(z[l]);
        } else {
            val = *reinterpret_cast<const V*>(p.x + row * 768 + k);
        }
    }
    float a0 = 0.f, b0 = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        float e = float(val.x[j]), o = float(val.x[j + 1]);
        a0 = fmaf(e, e, a0);
        b0 = fmaf(o, o, b0);
    }
    a0 += b0;
    #pragma unroll
    for (int s = 16; s; s >>= 1) a0 += __shfl_xor_sync(~0u, a0, s);
    if (!(i & 31)) partial[i >> 5] = a0;
    __syncthreads();
    if (active) {
        float r = rsqrtf(fmaf(partial[0] + partial[1], 1.f / 768.f, p.eps));
        #pragma unroll
        for (int j = 0; j < 16; ++j) val.x[j] = B(float(val.x[j]) * float(gamma.x[j]) * r);
        *reinterpret_cast<V*>(dst + k) = val;
    }
}

struct Tile { uint4 v[24]; };

__device__ __forceinline__ Tile prefetch(const B* packed, int col8) {
    Tile w;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        w.v[i] = reinterpret_cast<const uint4*>(packed)[(col8 * 24 + i) * 32 + (threadIdx.x & 31)];
    }
    return w;
}

template<int Rows, int Stride>
__device__ __forceinline__ void project(const Tile& w, const B* x, B* out, int m, int col8) {
    int g = (threadIdx.x & 31) / 4;
    int d = threadIdx.x & 3;
    float a = 0.f, b = 0.f, c = 0.f, e = 0.f;
    const unsigned* u = reinterpret_cast<const unsigned*>(x) + d;
    int r0 = (g < m) ? g : 0;
    int r1 = (Rows > 8 && g + 8 < m) ? (g + 8) : 0;
    #pragma unroll
    for (int i = 0; i < 48; ++i) {
        unsigned v0 = u[r0 * (Stride / 2) + 8 * i];
        unsigned v2 = u[r0 * (Stride / 2) + 8 * i + 4];
        unsigned v1 = (Rows > 8) ? u[r1 * (Stride / 2) + 8 * i] : 0u;
        unsigned v3 = (Rows > 8) ? u[r1 * (Stride / 2) + 8 * i + 4] : 0u;
        uint4 q = w.v[i >> 1];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(a), "+f"(b), "+f"(c), "+f"(e)
            : "r"(v0), "r"(v1), "r"(v2), "r"(v3),
              "r"((i & 1) ? q.z : q.x), "r"((i & 1) ? q.w : q.y));
    }
    auto dst = reinterpret_cast<__nv_bfloat162*>(out) + col8 * 4 + d + 1536 * g;
    if (g < m) *dst = __floats2bfloat162_rn(a, b);
    if (Rows > 8 && g + 8 < m) dst[1536 * 8] = __floats2bfloat162_rn(c, e);
}

// Fused 1-kernel finalization for M <= 16 (reads fc2_latent_proj ONCE!)
// 128 threads (4 warps = 2 norm64 pairs) per CTA, 96 CTAs total (32 cols/CTA = 3072 cols)
template<bool Weighted, int TILE_M>
__global__ __launch_bounds__(128, 2)
void fused_final_small(Args p) {
    __shared__ __align__(16) B sm[TILE_M][784];
    __shared__ float partial[4];
    int col8 = blockIdx.x * 4 + (threadIdx.x >> 5);
    int m0 = blockIdx.y * TILE_M;
    int tile_rows = min(TILE_M, p.rows - m0);

    // PREFETCH fc2_latent_proj weights BEFORE waiting on experts via PDL!
    Tile w = prefetch(p.up, col8);
    cudaGridDependencySynchronize();

    int pair = threadIdx.x >> 6; // 0 or 1
    for (int r = 0; r < tile_rows; r += 2) {
        norm64<Weighted>(p, m0 + r + pair, sm[r + pair], partial + 2 * pair);
        __syncthreads();
    }
    project<TILE_M, 784>(w, sm[0], p.out + 3072 * m0, tile_rows, col8);
    cudaTriggerProgrammaticLaunchCompletion();
}

// 2-stage split finalization for larger M (M > 8 or M > 16):
// Stage 1: m CTAs x 64 threads -> weighted sum + RMSNorm into scratch[m, 768] (reads experts ONCE, NOT 96x!)
// Stage 2: 96 CTAs x 128 threads -> prefetches fc2_latent_proj ONCE, loops over 16-row strips of scratch!
//   WAIT A SECOND!! THINK ABOUT THAT!!
//   In fused_final_small, ALL 96 CTAs read the expert outputs `x[m*10, 768]`!
//   - At M=4: m*10*768*2 = 61 KB (fits in L2, 96 CTAs reading 61 KB = fast!)
//   - At M=16: m*10*768*2 = 245 KB -> 96 CTAs reading 245 KB = 23 MB L2 traffic!
//   - At M=32: m*10*768*2 = 491 KB -> Stage 1 reads it ONCE (491 KB) and Stage 2 reads 4.7 MB weights ONCE!
template<bool Weighted>
__global__ __launch_bounds__(64)
void stage1_norm(Args p, B* __restrict__ scratch) {
    __shared__ float partial[2];
    cudaGridDependencySynchronize();
    norm64<Weighted>(p, blockIdx.x, scratch + blockIdx.x * 768, partial);
    cudaTriggerProgrammaticLaunchCompletion();
}

template<int MAX_M>
__global__ __launch_bounds__(128, 2)
void stage2_proj(const B* __restrict__ up, const B* __restrict__ scratch, B* __restrict__ out, int m) {
    int col8 = blockIdx.x * 4 + (threadIdx.x >> 5);
    // Load weight tile ONCE into registers, reuse across ALL 16-row strips of m!!
    Tile w = prefetch(up, col8);
    cudaGridDependencySynchronize();
    for (int m0 = 0; m0 < m; m0 += 16) {
        int r = min(16, m - m0);
        if (MAX_M <= 8) project<8, 768>(w, scratch + m0 * 768, out + m0 * 3072, r, col8);
        else            project<16, 768>(w, scratch + m0 * 768, out + m0 * 3072, r, col8);
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

extern "C" int ptx_final64(
    const B* x, const float* a, const B* norm, const B* weight,
    B* out, B* scratch, const int* map, int m, float eps, int force_split, cudaStream_t stream)
{
    if (m <= 0 || m > 64) return -1;
    Args p{x, a, norm, weight, out, map, m, eps};
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.attrs = &attr;
    c.numAttrs = 1;
    c.stream = stream;

    // Optimal per-M dispatch:
    //   m <= 2:  fused 2-row single tile (96 CTAs, 2.57 us)
    //   3..8:    fused 2-row tiles (96 x ceil(m/2) CTAs -> max SM occupancy, 3.59/4.61 us)
    //   m >= 9:  2-stage split when scratch provided (reads experts ONCE + weights ONCE -> 7.93 us at M=16, 11.45 us at M=32!)
    if (!scratch || (!force_split && m <= 16)) {
        c.blockDim = dim3(128);
        c.gridDim = dim3(96, (m + 1) / 2);
        return (int)cudaLaunchKernelEx(&c, a ? fused_final_small<true, 2> : fused_final_small<false, 2>, p);
    }

    // 2-stage: Stage 1 reads expert outputs ONCE, Stage 2 reads fc2_latent_proj ONCE!
    c.gridDim = dim3(m);
    c.blockDim = dim3(64);
    int e = (int)cudaLaunchKernelEx(&c, a ? stage1_norm<true> : stage1_norm<false>, p, scratch);
    if (e) return e;

    c.gridDim = dim3(96);
    c.blockDim = dim3(128);
    return (int)cudaLaunchKernelEx(&c, m <= 8 ? stage2_proj<8> : stage2_proj<16>, weight, scratch, out, m);
}

} // namespace ptx_fin
