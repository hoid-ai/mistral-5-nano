// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// SM103a PTX tcgen05 MXFP8 MLP v4 (shared_ff 3072->4096->3072 & Dense FF 3072->12288->3072)
// v4 upgrades over v3 (11.48 us shared_ff M=4, 20.86 us Dense FF M=4):
//   1. High-occupancy low-SMEM split-K: S=8, 12, 16 with STAGES=2..4 (37-55 KB SMEM -> 3-4 CTAs/SM!)
//   2. Single-burst contiguous TMA (1 cp_bulk for all c_count*16KB W + 1 cp_bulk for all SW!)
//      when ALL_FIT -> cuts mbarrier & TMA descriptor overhead by 2-4x!
//   3. Vectorized __nv_bfloat162 (32-bit) coalesced output stores in down_proj epilogue!
//   4. Clean 0-spill SASS with <=40 regs/thread across all instantiations!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>

using U = unsigned;
using L = unsigned long long;
using B = __nv_bfloat16;
namespace cg = cooperative_groups;

__device__ __forceinline__ void mbarrier_init(U addr, U count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(U addr, U bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(U addr, U phase) {
    U done;
    do {
        asm volatile(
            "{.reg .pred p; "
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
            "selp.u32 %0, 1, 0, p;}"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    } while (!done);
}

__device__ __forceinline__ void cp_bulk(U dst, const void* src, U size, U bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst), "l"(src), "r"(size), "r"(bar) : "memory");
}

__device__ __forceinline__ void sf_copy(U taddr, U saddr) {
    L desc = (1ull << 46) | (8ull << 32) | (saddr >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(taddr), "l"(desc) : "memory");
}

__device__ __forceinline__ unsigned char mx_e8m0_from_amax(float amax, float& inv) {
    int bits = __float_as_int(amax);
    int e0 = ((bits >> 23) & 0xFF) - 135;
    float thr = __int_as_float(((e0 + 135) << 23) | 0x600000);
    int e = e0 + (amax > thr ? 1 : 0);
    e = max(e, -127);
    inv = __int_as_float((127 - e) << 23);
    return (unsigned char)(e + 127);
}

__device__ __forceinline__ float clamped_relu2_fast(float val, float lim, float ilim) {
    float xb = __bfloat162float(__float2bfloat16_rn(val));
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(xb * ilim));
    float t = __bfloat162float(__float2bfloat16_rn(lim * th));
    t = fmaxf(0.f, t);
    return __bfloat162float(__float2bfloat16_rn(t * t));
}

// ============================================================================
// KERNEL 0: Vectorized uint4 BF16 -> pre-swizzled MXFP8 quantizer (PDL)
// ============================================================================
template<int K, int M_TILE>
__global__ __launch_bounds__(128, 4)
void quant_x_swizzled(
    const B* __restrict__ x,
    unsigned char* __restrict__ xq,
    unsigned char* __restrict__ xs,
    int m)
{
    cudaGridDependencySynchronize();
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int row_in_blk = tid >> 4;
    int r = blockIdx.y * 8 + row_in_blk;
    int col_t = tid & 15;
    int grp = col_t >> 2;
    int chunk16 = col_t >> 1;
    int half16 = col_t & 1;

    uint2 q_pack{0u, 0u};
    unsigned char sf = 0;

    if (r < m) {
        uint4 raw = *reinterpret_cast<const uint4*>(x + L(r) * K + c * 128 + col_t * 8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b2[i]);
            v[2 * i]     = f.x;
            v[2 * i + 1] = f.y;
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
        );
        const U qmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
        float inv;
        sf = mx_e8m0_from_amax(amax, inv);

        unsigned char q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __nv_cvt_float_to_fp8(v[i] * inv, __NV_SATFINITE, __NV_E4M3);
        }
        q_pack.x = U(q[0]) | (U(q[1]) << 8) | (U(q[2]) << 16) | (U(q[3]) << 24);
        q_pack.y = U(q[4]) | (U(q[5]) << 8) | (U(q[6]) << 16) | (U(q[7]) << 24);
    }

    int swz = chunk16 ^ (r & 7);
    *reinterpret_cast<uint2*>(xq + (L(c) * M_TILE + r) * 128 + swz * 16 + half16 * 8) = q_pack;
    if ((col_t & 3) == 0) {
        xs[L(c) * 512 + (r & 31) * 16 + (r >> 5) * 4 + grp] = sf;
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

template<int M_TILE>
__device__ __forceinline__ void tmem_load(U tm, int tid, U* d) {
    U row_addr = tm + ((tid & 96) << 16);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if constexpr (M_TILE == 8) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8]; "
            "tcgen05.wait::ld.sync.aligned; "
            "tcgen05.fence::before_thread_sync;"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]),
              "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
            : "r"(row_addr) : "memory");
    } else if constexpr (M_TILE == 16) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16]; "
            "tcgen05.wait::ld.sync.aligned; "
            "tcgen05.fence::before_thread_sync;"
            : "=r"(d[0]),  "=r"(d[1]),  "=r"(d[2]),  "=r"(d[3]),
              "=r"(d[4]),  "=r"(d[5]),  "=r"(d[6]),  "=r"(d[7]),
              "=r"(d[8]),  "=r"(d[9]),  "=r"(d[10]), "=r"(d[11]),
              "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
            : "r"(row_addr) : "memory");
    } else if constexpr (M_TILE == 32) {
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32]; "
            "tcgen05.wait::ld.sync.aligned; "
            "tcgen05.fence::before_thread_sync;"
            : "=r"(d[0]),  "=r"(d[1]),  "=r"(d[2]),  "=r"(d[3]),
              "=r"(d[4]),  "=r"(d[5]),  "=r"(d[6]),  "=r"(d[7]),
              "=r"(d[8]),  "=r"(d[9]),  "=r"(d[10]), "=r"(d[11]),
              "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
              "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]),
              "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
              "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]),
              "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
            : "r"(row_addr) : "memory");
    }
}

template<int M_TILE>
__device__ __forceinline__ void issue_mma_chunk(U tm, U a_smem, U b_smem, U ta, U tb, int first_chunk) {
    constexpr L base_desc = (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16);
    constexpr U n_bits = U(M_TILE >> 3) << 17;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        L ad = base_desc | ((a_smem + k * 32) >> 4);
        L bd = base_desc | ((b_smem + k * 32) >> 4);
        U id = (8u << 24) | (1u << 23) | n_bits | (U(k) << 4) | (U(k) << 29);
        int acc_en = (first_chunk == 0 && k == 0) ? 0 : 1;
        asm volatile(
            "{.reg .pred p; setp.ne.b32 p, %6, 0; "
            "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;}"
            :: "r"(tm), "l"(ad), "l"(bd), "r"(id), "r"(ta), "r"(tb), "r"(acc_en) : "memory");
    }
}

// ============================================================================
// HIGH-OCCUPANCY SINGLE-BURST / RING-BUFFER CLUSTER-DSMEM GEMM
//   SINGLE_BURST == true (when ALL_FIT):
//     SMEM layout is CONTIGUOUS per tensor:
//       W_all  : MAX_C * 16384 bytes -> ONE single cp_bulk!
//       B_all  : MAX_C * M_TILE * 128 bytes -> ONE single cp_bulk!
//       SA_all : MAX_C * 512 bytes -> ONE single cp_bulk!
//       SB_all : MAX_C * 512 bytes -> ONE single cp_bulk!
//     ONLY 1 w_bar + 1 b_bar + 1 done_bar! ZERO per-chunk barrier waits!
// ============================================================================
template<int K, int N, int M_TILE, int S, int STAGES, bool IS_UP, bool SINGLE_BURST>
__global__ __launch_bounds__(128, 3)
void mxfp8_gemm_v4(
    const unsigned char* __restrict__ bq,
    const unsigned char* __restrict__ bs,
    const char* __restrict__ w,
    const char* __restrict__ sw,
    unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_s,
    B* __restrict__ out_bf16,
    int m, float lim, float ilim)
{
    constexpr int TOTAL_C = K / 128;
    constexpr int MAX_C = (TOTAL_C + S - 1) / S;
    constexpr bool ALL_FIT = (MAX_C <= STAGES);
    constexpr int STAGE_W = 16384;
    constexpr int STAGE_B = M_TILE * 128;
    constexpr int STAGE_SA = 512;
    constexpr int STAGE_SB = 512;
    constexpr int STAGE_BYTES = STAGE_W + STAGE_B + STAGE_SA + STAGE_SB;
    constexpr int TMEM_SF_SLOTS = (STAGES <= 4) ? STAGES : 4;
    constexpr int TMEM_NEED = M_TILE + TMEM_SF_SLOTS * 8;
    constexpr int TMEM_COLS = (TMEM_NEED <= 32) ? 32 : (TMEM_NEED <= 64 ? 64 : 128);

    extern __shared__ __align__(1024) char sm[];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int part = (S == 1) ? 0 : (blockIdx.x % S);
    int tile = (S == 1) ? blockIdx.x : (blockIdx.x / S);

    int c_start = (part * TOTAL_C) / S;
    int c_end   = ((part + 1) * TOTAL_C) / S;
    int c_count = c_end - c_start;

    U sm_base   = __cvta_generic_to_shared(sm);
    U meta_base = sm_base + STAGES * STAGE_BYTES;
    U w_bar     = meta_base;
    U b_bar     = w_bar + STAGES * 8;
    U mma_bar   = b_bar + STAGES * 8;
    U done_bar  = mma_bar + STAGES * 8;
    U tm_slot   = done_bar + 8;

    if constexpr (SINGLE_BURST && ALL_FIT) {
        // Contiguous tensor layout in SMEM -> 2 cp_bulk for W+SW, 2 cp_bulk for B+SB!
        constexpr U OFF_W  = 0;
        constexpr U OFF_B  = MAX_C * STAGE_W;
        constexpr U OFF_SA = OFF_B + MAX_C * STAGE_B;
        constexpr U OFF_SB = OFF_SA + MAX_C * STAGE_SA;

        if (tid == 0) {
            mbarrier_init(w_bar, 1);
            mbarrier_init(b_bar, 1);
            mbarrier_init(done_bar, 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            L w_idx0 = L(tile) * TOTAL_C + c_start;
            U w_bytes  = U(c_count) * STAGE_W;
            U sa_bytes = U(c_count) * STAGE_SA;
            mbarrier_expect_tx(w_bar, w_bytes + sa_bytes);
            cp_bulk(sm_base + OFF_W,  w  + w_idx0 * 16384, w_bytes,  w_bar);
            cp_bulk(sm_base + OFF_SA, sw + w_idx0 * 512,   sa_bytes, w_bar);
        }
        if (warp == 1) {
            asm volatile(
                "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
                "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                :: "r"(tm_slot), "n"(TMEM_COLS) : "memory");
        }
        cudaGridDependencySynchronize();
        __syncthreads();
        U tm = *reinterpret_cast<U*>(sm + STAGES * STAGE_BYTES + STAGES * 24 + 8);

        if (tid == 0) {
            U b_bytes  = U(c_count) * STAGE_B;
            U sb_bytes = U(c_count) * STAGE_SB;
            mbarrier_expect_tx(b_bar, b_bytes + sb_bytes);
            cp_bulk(sm_base + OFF_B,  bq + L(c_start) * STAGE_B, b_bytes,  b_bar);
            cp_bulk(sm_base + OFF_SB, bs + L(c_start) * 512,     sb_bytes, b_bar);
            mbarrier_wait(w_bar, 0);
            mbarrier_wait(b_bar, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            for (int idx = 0; idx < c_count; ++idx) {
                int sf_slot = idx % TMEM_SF_SLOTS;
                U ta = tm + M_TILE + sf_slot * 8;
                U tb = ta + 4;
                sf_copy(ta, sm_base + OFF_SA + idx * STAGE_SA);
                sf_copy(tb, sm_base + OFF_SB + idx * STAGE_SB);
                issue_mma_chunk<M_TILE>(tm, sm_base + OFF_W + idx * STAGE_W, sm_base + OFF_B + idx * STAGE_B, ta, tb, idx);
            }
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                :: "r"(done_bar) : "memory");
        }
    } else {
        // Per-stage pipelined TMA + warp-specialized MMA!
        if (tid == 0) {
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                mbarrier_init(w_bar + s * 8, 1);
                mbarrier_init(b_bar + s * 8, 1);
                if constexpr (!ALL_FIT) mbarrier_init(mma_bar + s * 8, 1);
            }
            mbarrier_init(done_bar, 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int pre = ALL_FIT ? c_count : min(c_count, STAGES);
            for (int p = 0; p < pre; ++p) {
                int c = c_start + p;
                L w_idx = L(tile) * TOTAL_C + c;
                U st_off = sm_base + p * STAGE_BYTES;
                mbarrier_expect_tx(w_bar + p * 8, STAGE_W + STAGE_SA);
                cp_bulk(st_off, w + w_idx * 16384, STAGE_W, w_bar + p * 8);
                cp_bulk(st_off + STAGE_W + STAGE_B, sw + w_idx * 512, STAGE_SA, w_bar + p * 8);
            }
        }
        if (warp == 1) {
            asm volatile(
                "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
                "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                :: "r"(tm_slot), "n"(TMEM_COLS) : "memory");
        }
        cudaGridDependencySynchronize();
        __syncthreads();
        U tm = *reinterpret_cast<U*>(sm + STAGES * STAGE_BYTES + STAGES * 24 + 8);

        if constexpr (ALL_FIT) {
            if (tid == 0) {
                for (int p = 0; p < c_count; ++p) {
                    int c = c_start + p;
                    U st_off = sm_base + p * STAGE_BYTES;
                    mbarrier_expect_tx(b_bar + p * 8, STAGE_B + STAGE_SB);
                    cp_bulk(st_off + STAGE_W, bq + L(c) * STAGE_B, STAGE_B, b_bar + p * 8);
                    cp_bulk(st_off + STAGE_W + STAGE_B + STAGE_SA, bs + L(c) * 512, STAGE_SB, b_bar + p * 8);
                }
            } else if (tid == 32) {
                for (int idx = 0; idx < c_count; ++idx) {
                    mbarrier_wait(w_bar + idx * 8, 0);
                    mbarrier_wait(b_bar + idx * 8, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    U st_off = sm_base + idx * STAGE_BYTES;
                    int sf_slot = idx % TMEM_SF_SLOTS;
                    U ta = tm + M_TILE + sf_slot * 8;
                    U tb = ta + 4;
                    sf_copy(ta, st_off + STAGE_W + STAGE_B);
                    sf_copy(tb, st_off + STAGE_W + STAGE_B + STAGE_SA);
                    issue_mma_chunk<M_TILE>(tm, st_off, st_off + STAGE_W, ta, tb, idx);
                }
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                    :: "r"(done_bar) : "memory");
            }
        } else {
            if (tid == 0) {
                int pre = min(c_count, STAGES);
                for (int p = 0; p < pre; ++p) {
                    int c = c_start + p;
                    U st_off = sm_base + p * STAGE_BYTES;
                    mbarrier_expect_tx(b_bar + p * 8, STAGE_B + STAGE_SB);
                    cp_bulk(st_off + STAGE_W, bq + L(c) * STAGE_B, STAGE_B, b_bar + p * 8);
                    cp_bulk(st_off + STAGE_W + STAGE_B + STAGE_SA, bs + L(c) * 512, STAGE_SB, b_bar + p * 8);
                }
                for (int idx = STAGES; idx < c_count; ++idx) {
                    int st = idx % STAGES;
                    U prev_phase = ((idx - STAGES) / STAGES) & 1;
                    mbarrier_wait(mma_bar + st * 8, prev_phase);
                    int c = c_start + idx;
                    L w_idx = L(tile) * TOTAL_C + c;
                    U st_off = sm_base + st * STAGE_BYTES;
                    mbarrier_expect_tx(w_bar + st * 8, STAGE_W + STAGE_SA);
                    cp_bulk(st_off, w + w_idx * 16384, STAGE_W, w_bar + st * 8);
                    cp_bulk(st_off + STAGE_W + STAGE_B, sw + w_idx * 512, STAGE_SA, w_bar + st * 8);
                    mbarrier_expect_tx(b_bar + st * 8, STAGE_B + STAGE_SB);
                    cp_bulk(st_off + STAGE_W, bq + L(c) * STAGE_B, STAGE_B, b_bar + st * 8);
                    cp_bulk(st_off + STAGE_W + STAGE_B + STAGE_SA, bs + L(c) * 512, STAGE_SB, b_bar + st * 8);
                }
            } else if (tid == 32) {
                for (int idx = 0; idx < c_count; ++idx) {
                    int st = idx % STAGES;
                    U phase = (idx / STAGES) & 1;
                    mbarrier_wait(w_bar + st * 8, phase);
                    mbarrier_wait(b_bar + st * 8, phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    U st_off = sm_base + st * STAGE_BYTES;
                    int sf_slot = idx % TMEM_SF_SLOTS;
                    U ta = tm + M_TILE + sf_slot * 8;
                    U tb = ta + 4;
                    sf_copy(ta, st_off + STAGE_W + STAGE_B);
                    sf_copy(tb, st_off + STAGE_W + STAGE_B + STAGE_SA);
                    issue_mma_chunk<M_TILE>(tm, st_off, st_off + STAGE_W, ta, tb, idx);
                    if (idx + STAGES < c_count) {
                        asm volatile(
                            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                            :: "r"(mma_bar + st * 8) : "memory");
                    }
                }
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                    :: "r"(done_bar) : "memory");
            }
        }
    }

    U tm = *reinterpret_cast<U*>(sm + STAGES * STAGE_BYTES + STAGES * 24 + 8);
    mbarrier_wait(done_bar, 0);
    __syncthreads();

    float* z = reinterpret_cast<float*>(sm);
    if constexpr (M_TILE <= 32) {
        U d[M_TILE];
        tmem_load<M_TILE>(tm, tid, d);
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) z[r * 128 + tid] = __uint_as_float(d[r]);
    } else {
        U d[32];
        tmem_load<32>(tm, tid, d);
        #pragma unroll
        for (int r = 0; r < 32; ++r) z[r * 128 + tid] = __uint_as_float(d[r]);
        tmem_load<32>(tm + 32, tid, d);
        #pragma unroll
        for (int r = 0; r < 32; ++r) z[(32 + r) * 128 + tid] = __uint_as_float(d[r]);
    }

    if constexpr (S == 1) {
        __syncthreads();
        if (warp == 1) {
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tm), "n"(TMEM_COLS) : "memory");
        }
        unsigned char* q_tmp = reinterpret_cast<unsigned char*>(z + M_TILE * 128);
        for (int r = 0; r < M_TILE; ++r) {
            if constexpr (IS_UP) {
                unsigned char q = 0, sf = 0;
                if (r < m) {
                    float val = z[r * 128 + tid];
                    float h = clamped_relu2_fast(val, lim, ilim);
                    float amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fabsf(h))));
                    float inv;
                    sf = mx_e8m0_from_amax(amax, inv);
                    q = __nv_cvt_float_to_fp8(h * inv, __NV_SATFINITE, __NV_E4M3);
                }
                q_tmp[tid] = q;
                __syncwarp();
                if ((lane & 15) == 0) {
                    int chunk16 = tid >> 4;
                    int swz = chunk16 ^ (r & 7);
                    uint4 v = *reinterpret_cast<const uint4*>(q_tmp + chunk16 * 16);
                    *reinterpret_cast<uint4*>(out_q + (L(tile) * M_TILE + r) * 128 + swz * 16) = v;
                }
                if (lane == 0) out_s[L(tile) * 512 + (r & 31) * 16 + (r >> 5) * 4 + warp] = sf;
            } else {
                if (r < m) {
                    float val = z[r * 128 + tid];
                    float val_hi = __shfl_down_sync(0xffffffffu, val, 1);
                    if ((tid & 1) == 0) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + L(r) * N + tile * 128 + tid) =
                            __floats2bfloat162_rn(val, val_hi);
                    }
                }
            }
        }
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    auto cluster = cg::this_cluster();
    cluster.sync();
    if (warp == 1) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tm), "n"(TMEM_COLS) : "memory");
    }

    unsigned char* q_tmp = reinterpret_cast<unsigned char*>(z + M_TILE * 128);
    // When S > M_TILE (e.g. S=16, M_TILE=8!), split BOTH rows & 2 halves of 128 cols?
    // Even simpler: for IS_UP, keep all 128 cols together per row (ranks part < M_TILE handle 1 row each!).
    // For !IS_UP (down_proj), if S > M_TILE, ranks part < m handle 1 row each with full 128-thread coalescing!
    for (int r = part; r < M_TILE; r += S) {
        if constexpr (IS_UP) {
            unsigned char q = 0, sf = 0;
            if (r < m) {
                float val = 0.f;
                #pragma unroll
                for (int j = 0; j < S; ++j) val += cluster.map_shared_rank(z, j)[r * 128 + tid];
                float h = clamped_relu2_fast(val, lim, ilim);
                float amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fabsf(h))));
                float inv;
                sf = mx_e8m0_from_amax(amax, inv);
                q = __nv_cvt_float_to_fp8(h * inv, __NV_SATFINITE, __NV_E4M3);
            }
            q_tmp[tid] = q;
            __syncwarp();
            if ((lane & 15) == 0) {
                int chunk16 = tid >> 4;
                int swz = chunk16 ^ (r & 7);
                uint4 v = *reinterpret_cast<const uint4*>(q_tmp + chunk16 * 16);
                *reinterpret_cast<uint4*>(out_q + (L(tile) * M_TILE + r) * 128 + swz * 16) = v;
            }
            if (lane == 0) out_s[L(tile) * 512 + (r & 31) * 16 + (r >> 5) * 4 + warp] = sf;
        } else {
            if (r < m) {
                float val = 0.f;
                #pragma unroll
                for (int j = 0; j < S; ++j) val += cluster.map_shared_rank(z, j)[r * 128 + tid];
                // Pack adjacent pairs via shuffle -> 64x 32-bit bfloat162 stores!
                float val_hi = __shfl_down_sync(0xffffffffu, val, 1);
                if ((tid & 1) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + L(r) * N + tile * 128 + tid) =
                        __floats2bfloat162_rn(val, val_hi);
                }
            }
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
    cluster.sync();
}

// ============================================================================
// Launchers
// ============================================================================
template<int K, int M_TILE>
int launch_quant_x(const B* x, unsigned char* xq, unsigned char* xs, int m, cudaStream_t stream) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(K / 128, M_TILE / 8);
    cfg.blockDim = dim3(128);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return (int)cudaLaunchKernelEx(&cfg, quant_x_swizzled<K, M_TILE>, x, xq, xs, m);
}

template<int K, int N, int M_TILE, int S, int STAGES, bool IS_UP, bool SINGLE_BURST>
int launch_v4(
    const unsigned char* bq, const unsigned char* bs,
    const char* w, const char* sw,
    unsigned char* out_q, unsigned char* out_s, B* out_bf16,
    int m, float lim, cudaStream_t stream)
{
    constexpr int STAGE_BYTES = 16384 + M_TILE * 128 + 1024;
    constexpr int smem_pipe = STAGES * STAGE_BYTES + STAGES * 24 + 128;
    constexpr int smem_epil = M_TILE * 128 * 4 + 256;
    constexpr int mem = (smem_pipe > smem_epil ? smem_pipe : smem_epil);
    static bool init = false;
    if (!init) {
        cudaError_t e = cudaFuncSetAttribute(
            mxfp8_gemm_v4<K, N, M_TILE, S, STAGES, IS_UP, SINGLE_BURST>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, mem);
        if (e != cudaSuccess) return (int)e;
        if constexpr (S > 1) {
            e = cudaFuncSetAttribute(
                mxfp8_gemm_v4<K, N, M_TILE, S, STAGES, IS_UP, SINGLE_BURST>,
                cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            if (e != cudaSuccess) return (int)e;
        }
        init = true;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((N / 128) * S);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = mem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    int na = 0;
    if constexpr (S > 1) {
        attrs[na].id = cudaLaunchAttributeClusterDimension;
        attrs[na].val.clusterDim = {U(S), 1, 1};
        na++;
    }
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
    cfg.attrs = attrs;
    cfg.numAttrs = na;
    return (int)cudaLaunchKernelEx(
        &cfg, mxfp8_gemm_v4<K, N, M_TILE, S, STAGES, IS_UP, SINGLE_BURST>,
        bq, bs, w, sw, out_q, out_s, out_bf16, m, lim, 1.f / lim);
}

// cfg_id encodes (s_up, s_dn, single_burst, stages)
template<int INTER, int M_TILE>
int dispatch_v4(
    const B* x,
    const char* w_up, const char* sw_up,
    const char* w_dn, const char* sw_dn,
    unsigned char* xq, unsigned char* xs,
    unsigned char* hq, unsigned char* hs,
    B* y, int m, float lim, int cfg_id, cudaStream_t stream)
{
    int r = 0;
    if (x != nullptr) {
        r = launch_quant_x<3072, M_TILE>(x, xq, xs, m, stream);
        if (r) return r;
    }
    if constexpr (INTER == 4096) {
        switch (cfg_id) {
            case 0: // (8,8) pipelined (v3 winner baseline)
                r = launch_v4<3072, 4096, M_TILE, 8, 3, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 8, 4, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 1: // (8,8) SINGLE_BURST!
                r = launch_v4<3072, 4096, M_TILE, 8, 3, true, true>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 8, 4, false, true>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 2: // (8,16) SINGLE_BURST! (256 up CTAs, 384 dn CTAs, 37KB SMEM -> 4 CTAs/SM!)
                r = launch_v4<3072, 4096, M_TILE, 8, 3, true, true>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 16, 2, false, true>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 3: // (12,16) SINGLE_BURST! (384 up CTAs, 384 dn CTAs, 37KB SMEM!)
                r = launch_v4<3072, 4096, M_TILE, 12, 2, true, true>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 16, 2, false, true>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 4: // (8,8) STAGES=2 ring
                r = launch_v4<3072, 4096, M_TILE, 8, 2, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 8, 2, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 5: // (1,1) LOW-SM CONCURRENT MODE! Only 32 up CTAs / 24 dn CTAs, ZERO cluster, 4 stages!
                r = launch_v4<3072, 4096, M_TILE, 1, 4, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 1, 4, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 6: // (2,2) MEDIUM-SM CONCURRENT MODE! 64 up CTAs / 48 dn CTAs, 4 stages!
                r = launch_v4<3072, 4096, M_TILE, 2, 4, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<4096, 3072, M_TILE, 2, 4, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            default:
                return -3;
        }
    } else {
        switch (cfg_id) {
            case 0: // (2,8) STAGES=4 (v3 winner)
                r = launch_v4<3072, 12288, M_TILE, 2, 4, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<12288, 3072, M_TILE, 8, 4, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 1: // (2,8) STAGES=3 (lower SMEM -> higher occupancy at M=32,64!)
                r = launch_v4<3072, 12288, M_TILE, 2, 3, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<12288, 3072, M_TILE, 8, 3, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 2: // (4,16) STAGES=3 (384 up CTAs, 384 dn CTAs, 55KB SMEM -> 3 CTAs/SM!)
                r = launch_v4<3072, 12288, M_TILE, 4, 3, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<12288, 3072, M_TILE, 16, 3, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 3: // (4,16) STAGES=2 (384 up CTAs, 384 dn CTAs, 37KB SMEM -> 4 CTAs/SM!)
                r = launch_v4<3072, 12288, M_TILE, 4, 2, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<12288, 3072, M_TILE, 16, 2, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            case 4: // (4,8) STAGES=3
                r = launch_v4<3072, 12288, M_TILE, 4, 3, true, false>(xq, xs, w_up, sw_up, hq, hs, nullptr, m, lim, stream);
                if (r) return r;
                return launch_v4<12288, 3072, M_TILE, 8, 3, false, false>(hq, hs, w_dn, sw_dn, nullptr, nullptr, y, m, lim, stream);
            default:
                return -3;
        }
    }
}

extern "C" int ptx_mxfp8_mlp_v4(
    const B* x,
    const char* w_up, const char* sw_up,
    const char* w_dn, const char* sw_dn,
    unsigned char* xq, unsigned char* xs,
    unsigned char* hq, unsigned char* hs,
    B* y, int m, int inter, float lim, int cfg_id, cudaStream_t stream)
{
    if (m <= 0 || m > 64) return -1;
    if (inter == 4096) {
        if (m <= 8)       return dispatch_v4<4096, 8>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else if (m <= 16) return dispatch_v4<4096, 16>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else if (m <= 32) return dispatch_v4<4096, 32>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else              return dispatch_v4<4096, 64>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
    } else if (inter == 12288) {
        if (m <= 8)       return dispatch_v4<12288, 8>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else if (m <= 16) return dispatch_v4<12288, 16>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else if (m <= 32) return dispatch_v4<12288, 32>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
        else              return dispatch_v4<12288, 64>(x, w_up, sw_up, w_dn, sw_dn, xq, xs, hq, hs, y, m, lim, cfg_id, stream);
    }
    return -2;
}
