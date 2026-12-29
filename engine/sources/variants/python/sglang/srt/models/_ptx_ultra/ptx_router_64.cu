// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// SM103a PTX Fused Router + Latent Proj + MXFP8 Quant + On-GPU Deduplicated Route Builder
// Supports M = 1..64 (extending V2F/V3W's M<=16 limit and extending on-GPU fi_group from M<=4 to M<=16!).
// Zero weight re-reads across M=1..64: keeps gate/latent weights in registers across 16-row MMA strips.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace ptx_rt {
using bf16 = __nv_bfloat16;
using u = unsigned;

struct Args {
    const bf16 *x, *gate, *latent;
    const float *bias;
    float *tmp, *weights;
    int *ids;
    unsigned char *q, *s;
    float scale;
    int m;
    int *metadata; // Layout for 2<=m<=16:
                   //   e:     [0 .. 160)             (max 160 distinct experts)
                   //   l:     [160 .. 320)           (mn_limit per tile)
                   //   inv:   [320 .. 480)           (m*10 inv mapping)
                   //   perm:  [480 .. 480 + 160*16)  (max 2560 ints)
                   //   count: [3040]                 (1 int)
                   // Total = 3044 ints (~12 KB)
};

struct alignas(32) Vec { u v[8]; };
__device__ __forceinline__ Vec vec(const bf16* ptr) { return *reinterpret_cast<const Vec*>(ptr); }
constexpr u MASK = 0xffffffffu;

__device__ __forceinline__ float sum6(const float* p, int stride) {
    float v = p[0];
    #pragma unroll
    for (int i = 1; i < 6; ++i) v = __fadd_rn(v, p[i * stride]);
    return v;
}

// Project B rows (B in {1, 2, 8, 16, 32, 64})
// For B >= 8: processes in strips of min(B, 16) rows while keeping weight tiles in registers!
template<int B>
__device__ __forceinline__ void project(Args a, int cta) {
    int t = threadIdx.x, w = t / 32, l = t % 32;
    const bf16* mat = cta < 128 ? a.gate : a.latent;
    mat += (cta < 128 ? cta : cta - 128) * 4 * 3072;

    if constexpr (B <= 2) {
        Vec wt[4], x[B];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wt[j] = vec(mat + j * 3072 + t * 16);
        #pragma unroll
        for (int i = 0; i < B; ++i) x[i] = vec(a.x + i * 3072 + t * 16);
        __shared__ __align__(16) float sm[6][4 * B];
        #pragma unroll
        for (int i = 0; i < 4 * B; ++i) {
            float v = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned short aa = x[i / 4].v[k / 2] >> (16 * (k % 2));
                unsigned short bb = wt[i % 4].v[k / 2] >> (16 * (k % 2));
                asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(v) : "h"(aa), "h"(bb));
            }
            #pragma unroll
            for (int j = 16; j; j >>= 1) v = __fadd_rn(v, __shfl_xor_sync(MASK, v, j));
            if (l == 0) sm[w][i] = v;
        }
        __syncthreads();
        if (t < 4 * B) a.tmp[(t / 4) * 1280 + 4 * cta + t % 4] = sum6(sm[0] + t, 4 * B);
    } else {
        constexpr int STRIP = (B <= 8) ? 8 : 16;
        constexpr int N = STRIP / 8; // 1 or 2
        constexpr int NUM_STRIPS = B / STRIP; // 1 for B<=16, 2 for B=32, 4 for B=64
        int g = l / 4, h = l % 4, rank = cta % 4, chunk = rank * 768 + w * 128 + h * 16;
        mat -= rank * 4 * 3072;

        // Load weight tile ONCE into registers, reused across all NUM_STRIPS!
        Vec wt[2][2];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wt[c][j] = vec(mat + (g + 8 * j) * 3072 + chunk + c * 64);
            }
        }
        __shared__ __align__(16) float sm[6][128 * N];

        #pragma unroll
        for (int s = 0; s < NUM_STRIPS; ++s) {
            int row_base = s * STRIP;
            if (row_base >= a.m) break;
            Vec x[2][N];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    x[c][i] = vec(a.x + min(a.m - 1, row_base + g + 8 * i) * 3072 + chunk + c * 64);
                }
            }
            if (s > 0) __syncthreads();
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                float acc[2][4] = {};
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    #pragma unroll
                    for (int k = 0; k < 8; k += 2) {
                        auto& d = acc[c];
                        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                            : "r"(wt[c][0].v[k]), "r"(wt[c][1].v[k]), "r"(wt[c][0].v[k + 1]), "r"(wt[c][1].v[k + 1]),
                              "r"(x[c][i].v[k]), "r"(x[c][i].v[k + 1]));
                    }
                }
                float4 val;
                #pragma unroll
                for (int j = 0; j < 4; ++j) reinterpret_cast<float*>(&val)[j] = acc[0][j] + acc[1][j];
                reinterpret_cast<float4*>(sm[w])[32 * i + l] = val;
            }
            __syncthreads();
            for (int z = t; z < 128 * N; z += 192) {
                int row = row_base + z / 128 * 8 + (z / 4) % 4 * 2 + z % 2;
                int col = cta / 4 * 16 + z / 16 % 8 + z / 2 % 2 * 8;
                if (row < a.m) a.tmp[(row * 4 + rank) * 1280 + col] = sum6(sm[0] + z, 128 * N);
            }
        }
    }
}

__device__ __forceinline__ float sigmoid(float x) {
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x));
    return __fdividef(1.f, 1.f + e);
}

template<bool SPLIT>
__device__ __forceinline__ float load_tmp(const float* base, int i) {
    float v = base[i];
    if constexpr (SPLIT) {
        #pragma unroll
        for (int j = 1; j < 4; ++j) v = __fadd_rn(v, base[1280 * j + i]);
    }
    return v;
}

template<bool SPLIT>
__device__ __forceinline__ void do_topk_warp(Args a, int row, int* winners) {
    int lane = threadIdx.x & 31;
    constexpr int stride = SPLIT ? 5120 : 1280;
    const float* p = a.tmp + row * stride;
    int scores[16];
    float prob[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int id = lane + 32 * j;
        float x = load_tmp<SPLIT>(p, id);
        prob[j] = sigmoid(x);
        float key = prob[j] + a.bias[id];
        int b = __float_as_int(isnan(key) ? CUDART_INF_F : key);
        scores[j] = b < 0 ? b ^ 0x7fffffff : b;
    }
    int winner = 0;
    float val = 0.f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        int mx = scores[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) mx = max(mx, scores[j]);
        mx = __reduce_max_sync(MASK, mx);
        int id = 512;
        float v = 0.f;
        #pragma unroll
        for (int j = 15; j >= 0; --j) {
            if (scores[j] == mx) { id = lane + 32 * j; v = prob[j]; }
        }
        int best = __reduce_min_sync(MASK, id);
        float value = __shfl_sync(MASK, v, best & 31);
        if (lane == k) { winner = best; val = value; }
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (lane + 32 * j == best) scores[j] = (-2147483647 - 1);
    }
    float sum = val;
    #pragma unroll
    for (int j = 8; j; j >>= 1) sum += __shfl_xor_sync(MASK, sum, j);
    if (lane < 10) {
        a.ids[10 * row + lane] = winner;
        if (winners) winners[10 * row + lane] = winner;
        a.weights[10 * row + lane] = __fdividef(val, sum + 1e-20f) * a.scale;
    }
}

template<bool SPLIT>
__device__ __forceinline__ void do_quant_warp(Args a, int group) {
    int lane = threadIdx.x & 31;
    constexpr int stride = SPLIT ? 5120 : 1280;
    int row = group / 24, col = (group % 24) * 32 + lane;
    float v = __bfloat162float(__float2bfloat16_rn(load_tmp<SPLIT>(a.tmp + row * stride, 512 + col)));
    float mx = __int_as_float(__reduce_max_sync(MASK, __float_as_int(fabsf(v))));
    int sf = (__float_as_uint(mx * (1.f / 448.f)) + 0x7fffff) >> 23;
    float inv = __uint_as_float((254 - min(sf, 254)) << 23);
    a.q[group * 32 + lane] = __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) a.s[group] = sf;
}

// General on-GPU deduplicated route builder for 2 <= M <= 16 (n = m * 10 <= 160 slots)!
// Every expert appears <= M <= 16 times -> EXACTLY 1 tile (tile_tokens_dim = 16) per distinct expert!
// Called by CTA 0 with >= 160 threads (5+ warps).
// Metadata layout:
//   e:     out[0 .. 160)
//   l:     out[160 .. 320)
//   inv:   out[320 .. 480)
//   perm:  out[480 .. 480 + 160*16)
//   count: out[3040]
template<int NWORDS>
__device__ __forceinline__ void fi_group_gen(const int* winners, int* out, int m) {
    __shared__ u leaders[NWORDS];
    __syncthreads();
    int i = threadIdx.x;
    int n = m * 10;
    int id = (i < n) ? winners[i] : -1;

    u bits[NWORDS];
    #pragma unroll
    for (int w = 0; w < NWORDS; ++w) bits[w] = 0u;

    int first_idx = -1;
    int total_same = 0;
    int rank = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            if (winners[j] == id) {
                if (first_idx < 0) first_idx = j;
                if (j < i) rank++;
                total_same++;
            }
        }
    }
    bool first = (i < n) && (first_idx == i);
    u mask = __ballot_sync(MASK, first);
    if ((i < NWORDS * 32) && ((i & 31) == 0)) leaders[i >> 5] = mask;
    __syncthreads();

    u L[NWORDS];
    #pragma unroll
    for (int w = 0; w < NWORDS; ++w) L[w] = leaders[w];

    if (i == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < NWORDS; ++w) tot += __popc(L[w]);
        out[3040] = tot;
    }
    if (i < n) {
        int fw = first_idx >> 5;
        int fb = first_idx & 31;
        int tile = 0;
        #pragma unroll
        for (int w = 0; w < NWORDS; ++w) {
            if (w < fw) tile += __popc(L[w]);
            else if (w == fw) tile += __popc(L[w] & ((1u << fb) - 1u));
        }
        if (first) {
            out[tile] = id;
            out[160 + tile] = 16 * tile + total_same;
        }
        out[320 + i] = 16 * tile + rank;
        out[480 + 16 * tile + rank] = i;
    }
}

template<int B>
__global__ __launch_bounds__(192)
void proj_kern(Args a) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    project<B>(a, blockIdx.x);
}

// Fast fused finish + fi_group for 2 <= M <= 16:
//   CTA 0 has MAX_W warps (>= max(m, 5) warps) -> computes ALL m topk rows + fi_group!
//   CTAs 1..((24*m + 3)/4) have 4 warps each -> compute all 24*m MXFP8 quant groups!
// Wait: uniform blockDim across grid -> use blockDim = 128 for m<=4, 256 for 5<=m<=8, 512 for 9<=m<=16!
//   CTA 0 runs topk for rows 0..m-1 + fi_group!
//   CTAs 1..N_Q run quant groups! (CTA 0's unused warps also stay clean/fast!)
template<bool SPLIT, int BLK_WARPS, int NWORDS>
__global__ __launch_bounds__(BLK_WARPS * 32)
void finish_grouped_kern(Args a) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    int warp = threadIdx.x >> 5;
    if (blockIdx.x == 0) {
        __shared__ int winners[160];
        if (warp < a.m) {
            do_topk_warp<SPLIT>(a, warp, winners);
        }
        fi_group_gen<NWORDS>(winners, a.metadata, a.m);
    } else {
        int group = (blockIdx.x - 1) * BLK_WARPS + warp;
        if (group < 24 * a.m) {
            do_quant_warp<SPLIT>(a, group);
        }
    }
}

// General finish without fi_group (for M == 1 or M > 16):
template<bool SPLIT>
__global__ __launch_bounds__(128)
void finish_plain_kern(Args a) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    int w = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (w < a.m) {
        do_topk_warp<SPLIT>(a, w, nullptr);
    } else if (w < 25 * a.m) {
        do_quant_warp<SPLIT>(a, w - a.m);
    }
}

extern "C" int ptx_router64(Args a, cudaStream_t stream) {
    if (a.m <= 0 || a.m > 64) return -1;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cfg.gridDim = dim3(320);
    cfg.blockDim = dim3(192);

    auto fn = a.m <= 1 ? proj_kern<1> :
              a.m <= 2 ? proj_kern<2> :
              a.m <= 8 ? proj_kern<8> :
              a.m <= 16 ? proj_kern<16> :
              a.m <= 32 ? proj_kern<32> : proj_kern<64>;
    int r = (int)cudaLaunchKernelEx(&cfg, fn, a);
    if (r) return r;

    if (a.metadata != nullptr && a.m >= 2 && a.m <= 8) {
        if (a.m <= 2) {
            constexpr int W = 4;
            cfg.blockDim = dim3(W * 32);
            cfg.gridDim = dim3(1 + (24 * a.m + W - 1) / W);
            return (int)cudaLaunchKernelEx(&cfg, finish_grouped_kern<false, W, 1>, a);
        } else if (a.m <= 4) {
            constexpr int W = 4;
            cfg.blockDim = dim3(W * 32);
            cfg.gridDim = dim3(1 + (24 * a.m + W - 1) / W);
            return (int)cudaLaunchKernelEx(&cfg, finish_grouped_kern<true, W, 2>, a);
        } else {
            constexpr int W = 8;
            cfg.blockDim = dim3(W * 32);
            cfg.gridDim = dim3(1 + (24 * a.m + W - 1) / W);
            return (int)cudaLaunchKernelEx(&cfg, finish_grouped_kern<true, W, 3>, a);
        }
    } else {
        cfg.blockDim = dim3(128);
        cfg.gridDim = dim3((25 * a.m + 3) / 4);
        return (int)cudaLaunchKernelEx(&cfg, a.m <= 2 ? finish_plain_kern<false> : finish_plain_kern<true>, a);
    }
}

} // namespace ptx_rt
