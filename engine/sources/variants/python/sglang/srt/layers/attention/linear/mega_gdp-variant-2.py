# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Persistent SM103a (B300) PTX GDP Ultrakernel — Mistral 5 Nano TP1.

Supports verify chain lengths T in {2, 3, 4} and arbitrary batch B >= 1 (including B=3/12 rows,
B=8/32 rows, B=16/64 rows, B=32/64 rows), padding slots (slot < 0), decay_upper clamping,
and overlapping/non-overlapping conv window layouts.

Two clean runtime profiles:
  - standalone=True  (12 GDP-alone layers):
      * B <= 4: 1-pass 736-thread coalesced 128-bit uint4 conv + SM103a f32x2 recurrence
                (or optional Split-V 2-kernel PDL `pipe2_sv4` at B=1).
      * B >= 5: 512-thread high-occupancy (2 CTAs/SM, <=64 regs) + streaming ld/st.global.cs.
  - standalone=False (20 joint GDP+MoE layers — concurrency-friendly):
      * B <= 4: compact 512-thread (24*B CTAs, 2 CTAs/SM, <=64 regs) leaving SMs free for MoE.
      * B >= 5: compact 512-thread + streaming ld/st.global.cs to prevent L2 thrashing of MoE weights.

Zero register spills (LDL=0, STL=0, LOCAL=0B) across all compiled kernels verified via sass_sensor.py.
"""
import ctypes as C
import functools
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional

import torch


class GdpArgs(C.Structure):
    _fields_ = [
        (k, C.c_void_p)
        for k in (
            'projected core slots rows state window conv_w upper logA dt ssm scratch norm_w '
            'v_buf kq_raw kq_ss g_buf val_buf ss_part done_cnt'
        ).split()
    ] + [(k, C.c_int) for k in 'ss sc st ws wt wc ww'.split()] + [('eps', C.c_float)]


_SO_PATH: Optional[Path] = None


def get_so_path() -> Optional[Path]:
    """Return path to compiled .so (if built), useful for sass_sensor.py inspection."""
    return _SO_PATH


@functools.cache
def library(persist_dir: Optional[str] = None):
    global _SO_PATH
    if persist_dir is not None:
        d = Path(persist_dir)
        d.mkdir(parents=True, exist_ok=True)
        cu = d / 'mega_gdp_ptx.cu'
        so = d / 'mega_gdp_ptx.so'
        cu.write_text(SOURCE)
        subprocess.run(
            ['nvcc', '-gencode', 'arch=compute_103a,code=sm_103a', '-std=c++17', '-O3',
             '--shared', '-Xcompiler=-fPIC', '--cudart=shared', str(cu), '-o', str(so)],
            check=True,
        )
        _SO_PATH = so
        lib = C.CDLL(str(so))
    else:
        d = Path(__file__).resolve().parent
        cu = d / '_mega_gdp_ptx.cu'
        so = d / '_mega_gdp_ptx.so'
        if not so.exists():
            tmp_so = d / f'._mega_gdp_ptx.{os.getpid()}.so'
            cu.write_text(SOURCE)
            subprocess.run(
                ['nvcc', '-gencode', 'arch=compute_103a,code=sm_103a', '-std=c++17', '-O3',
                 '--shared', '-Xcompiler=-fPIC', '--cudart=shared', str(cu), '-o', str(tmp_so)],
                check=True,
            )
            os.replace(tmp_so, so)
        _SO_PATH = so
        lib = C.CDLL(str(so))
    lib.mega_gdp_ptx.argtypes = [C.c_void_p, C.POINTER(GdpArgs), C.c_int, C.c_int, C.c_int]
    return lib


# Variant IDs:
#   0: sv1_512    (512t, 2 CTAs/SM, coalesced 128-bit conv, normal ld/st — compact B<=4 GDP+MoE)
#   1: sv1_512_cs (512t, 2 CTAs/SM, coalesced 128-bit conv, ld/st.global.cs — high-B & low-L2-pollution)
#   2: sv1_736    (736t, 1-pass coalesced 128-bit conv — standalone B<=4)
#   3: pipe2_sv4  (Split-V SV=4, 192t prep + 128t rec + last-CTA norm, zero cluster — optional B=1 standalone)
VARIANT_MAP = {
    'sv1_512': 0,
    'sv1_512_cs': 1,
    'sv1_736': 2,
    'pipe2_sv4': 3,
}

_WORKSPACE = {}


def _get_workspace(device: torch.device, batch: int, steps: int):
    key = device.index
    ws = _WORKSPACE.get(key)
    need_b = max(batch, 16)
    need_t = max(steps, 4)
    if ws is None or ws['max_b'] < need_b or ws['max_t'] < need_t:
        ws = {
            'max_b': need_b,
            'max_t': need_t,
            'v_buf': torch.empty((need_b, 24, need_t, 3, 64), device=device, dtype=torch.bfloat16),
            'kq_raw': torch.empty((need_b, 24, need_t, 4, 128), device=device, dtype=torch.bfloat16),
            'kq_ss': torch.empty((need_b, 24, need_t, 4), device=device, dtype=torch.float32),
            'g_buf': torch.empty((need_b, 24, need_t, 4), device=device, dtype=torch.float32),
            'val_buf': torch.empty((need_b * need_t, 1536), device=device, dtype=torch.float32),
            'ss_part': torch.empty((need_b * 24, need_t, 4), device=device, dtype=torch.float32),
            'done_cnt': torch.zeros((need_b * 24,), device=device, dtype=torch.int32),
        }
        _WORKSPACE[key] = ws
    return ws


def select_variant(batch: int, steps: int, standalone: bool = True, variant: Optional[str] = None) -> int:
    if variant is not None:
        return VARIANT_MAP[variant]
    if standalone:
        # 12 GDP-alone layers: 736t 1-pass coalesced conv wins B=1..4; 512t 2-CTA/SM + .cs wins B>=5
        if batch <= 4:
            return 2  # sv1_736
        return 1      # sv1_512_cs
    else:
        # 20 GDP+MoE layers: compact 512t (2 CTAs/SM) avoids 736t slowdown on joint 4-row blocks
        # and uses .cs streaming at B>=5 so 25-50MB scratch doesn't evict MoE weights from L2
        if batch <= 4:
            return 0  # sv1_512
        return 1      # sv1_512_cs


def run(
    mixer,
    hidden,
    cache,
    slots,
    rows,
    *,
    mode: int = 1,
    projected=None,
    steps: Optional[int] = None,
    standalone: bool = True,
    variant: Optional[str] = None,
):
    layer = mixer.attn
    state = cache.conv[0]
    win = cache.intermediate_conv_window[0]
    ssm = cache.temporal
    scratch = cache.intermediate_ssm

    T = int(steps) if steps is not None else int(scratch.shape[1])
    assert T in (2, 3, 4), f'Unsupported verify steps T={T} (expected 2, 3, or 4)'
    nt = hidden.shape[0]
    b = nt // T
    assert b * T == nt and b >= 1 and mode in (1, 4), (nt, T, mode)
    assert hidden.shape == (nt, 3072) and hidden.is_contiguous()
    assert ssm.shape[1:] == (24, 64, 128) and scratch.shape[1:] == (T, 24, 64, 128)
    assert ssm.is_contiguous() and scratch.is_contiguous()
    assert ssm.dtype == scratch.dtype == torch.float32
    assert state.shape[1:] == (16896, 3) and win.shape[1:] == (T, 16896, 3)
    assert layer.conv_weights.shape == (16896, 4) and layer.conv_weights.is_contiguous()
    assert layer.conv_weights.dtype == state.dtype == win.dtype == hidden.dtype == torch.bfloat16
    assert slots.dtype == rows.dtype == torch.int32 and slots.is_contiguous() and rows.is_contiguous()
    assert slots.numel() >= b and rows.numel() >= b
    assert layer.dt_bias.dtype == layer.A_log.dtype == torch.float32
    assert layer.decay_upper is None or layer.decay_upper.dtype == torch.float32
    assert mixer.norm.weight.dtype == torch.bfloat16 and mixer.norm.weight.numel() == 1536

    if projected is None:
        projected, _ = mixer.in_proj(hidden)
    assert projected.is_contiguous() and projected.shape == (nt, 18528) and projected.dtype == torch.bfloat16

    core = hidden.new_empty((nt, 1536))
    vid = select_variant(b, T, standalone=standalone, variant=variant)

    if vid == 3:
        ws = _get_workspace(hidden.device, b, T)
        ws_ptrs = (ws['v_buf'], ws['kq_raw'], ws['kq_ss'], ws['g_buf'], ws['val_buf'], ws['ss_part'], ws['done_cnt'])
    else:
        ws_ptrs = (None,) * 7

    tensors = (
        projected, core, slots, rows, state, win, layer.conv_weights,
        layer.decay_upper, layer.A_log, layer.dt_bias, ssm, scratch, mixer.norm.weight,
        *ws_ptrs,
    )
    args = GdpArgs(
        *(t.data_ptr() if t is not None else 0 for t in tensors),
        *state.stride(), *win.stride(), mixer.norm.eps,
    )
    err = library().mega_gdp_ptx(torch.cuda.current_stream().cuda_stream, C.byref(args), b, T, vid)
    if err:
        raise RuntimeError(f'mega_gdp_ptx CUDA error: {err}')
    if mode >= 4:
        return core
    out, _ = mixer.out_proj(core, skip_all_reduce=True)
    return out


_seen = set()


def try_verify(mixer, hidden, batch, *, standalone: bool = True, variant: Optional[str] = None):
    if not batch.forward_mode.is_target_verify() or not mixer.fused_gdp:
        return None
    T = getattr(batch.spec_info, 'draft_token_num', 0)
    if T not in (2, 3, 4):
        return None
    nt = hidden.shape[0]
    if nt == 0 or nt % T != 0:
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend, select_verify_intermediate_state_indices
    be = getattr(get_attn_backend(), 'linear_attn_backend', None)
    if not isinstance(be, GDPAttnBackend) or not be.fused_gdp or be.forward_metadata.retrieve_parent_token is not None:
        return None
    slots = be.forward_metadata.mamba_cache_indices
    if slots.dtype != torch.int32:
        return None
    b = nt // T
    rows = select_verify_intermediate_state_indices(
        be.verify_intermediate_state_indices, batch.req_pool_indices,
        lambda: slots[:b] >= 0, be.req_to_token_pool.size,
    )
    key = (nt, T, standalone, variant)
    if key not in _seen:
        _seen.add(key)
        vid = select_variant(b, T, standalone=standalone, variant=variant)
        print(f'PTX_GDP verify rows={nt} B={b} T={T} standalone={standalone} vid={vid}', flush=True)
    return run(
        mixer, hidden, be.state_layer_cache(mixer.attn.layer_id), slots, rows,
        mode=1, steps=T, standalone=standalone, variant=variant,
    )


SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

using bf = __nv_bfloat16;

struct GdpArgs {
    const bf* projected;
    bf* core;
    const int* slots;
    const int* rows;
    bf* state;
    bf* window;
    const bf* conv_w;
    const float* upper;
    const float* logA;
    const float* dt;
    const float* ssm;
    float* scratch;
    const bf* norm_w;
    bf* v_buf;
    bf* kq_raw;
    float* kq_ss;
    float* g_buf;
    float* val_buf;
    float* ss_part;
    unsigned* done_cnt;
    int ss, sc, st, ws, wt, wc, ww;
    float eps;
};

namespace ptx_gdp {

__device__ __forceinline__ float recip(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float lg2a(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float reduce32(float x) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

__device__ __forceinline__ float reduce_width(float x, int width) {
#pragma unroll
    for (int i = width >> 1; i > 0; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

__device__ __forceinline__ float2 madd2(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
    long long x = __double_as_longlong(*reinterpret_cast<double*>(&a));
    long long y = __double_as_longlong(*reinterpret_cast<double*>(&b));
    long long z = __double_as_longlong(*reinterpret_cast<double*>(&c));
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(z) : "l"(x), "l"(y), "l"(z));
    return *reinterpret_cast<float2*>(&z);
#else
    return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 mul2(float2 a, float2 b) {
#if __CUDA_ARCH__ >= 1000
    long long x = __double_as_longlong(*reinterpret_cast<double*>(&a));
    long long y = __double_as_longlong(*reinterpret_cast<double*>(&b));
    long long z;
    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(z) : "l"(x), "l"(y));
    return *reinterpret_cast<float2*>(&z);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ float4 ld_cs_f4(const float* p) {
    float4 v;
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cs_f4(float* p, float4 v) {
    asm("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

template<int L, bool CS>
struct Vec {
    static constexpr int N = 128 / (4 * L);
    float4 a[N];
    __device__ __forceinline__ void load_gmem(const float* p) {
#pragma unroll
        for (int i = 0; i < N; i++) {
            if constexpr (CS) a[i] = ld_cs_f4(p + 4 * L * i);
            else a[i] = reinterpret_cast<const float4*>(p)[L * i];
        }
    }
    __device__ __forceinline__ void load_smem(const float* p) {
#pragma unroll
        for (int i = 0; i < N; i++) a[i] = reinterpret_cast<const float4*>(p)[L * i];
    }
    __device__ __forceinline__ void store_gmem(float* p) const {
#pragma unroll
        for (int i = 0; i < N; i++) {
            if constexpr (CS) st_cs_f4(p + 4 * L * i, a[i]);
            else reinterpret_cast<float4*>(p)[L * i] = a[i];
        }
    }
    __device__ __forceinline__ void scale(float d) {
        float2 dd = make_float2(d, d);
#pragma unroll
        for (int i = 0; i < N; i++) {
            float2 xy = mul2(make_float2(a[i].x, a[i].y), dd);
            float2 zw = mul2(make_float2(a[i].z, a[i].w), dd);
            a[i] = make_float4(xy.x, xy.y, zw.x, zw.y);
        }
    }
    __device__ __forceinline__ float dot(const Vec& b) const {
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float4 t = a[i], u = b.a[i];
            sum = madd2(make_float2(t.x, t.y), make_float2(u.x, u.y), sum);
            sum = madd2(make_float2(t.z, t.w), make_float2(u.z, u.w), sum);
        }
        float s = sum.x + sum.y;
#pragma unroll
        for (int j = 1; j < L; j <<= 1) s += __shfl_xor_sync(0xffffffffu, s, j);
        return s;
    }
    __device__ __forceinline__ void update(float d, const Vec& b) {
        float2 delta = make_float2(d, d);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const float4 t = a[i], u = b.a[i];
            float2 xy = madd2(make_float2(u.x, u.y), delta, make_float2(t.x, t.y));
            float2 zw = madd2(make_float2(u.z, u.w), delta, make_float2(t.z, t.w));
            a[i] = make_float4(xy.x, xy.y, zw.x, zw.y);
        }
    }
};

// Coalesced 128-bit warp-staged width-4 conv for 32 consecutive channels [c_base .. c_base+31].
// Uses exact scalar fallback if non-standard strides are passed.
template<int T>
__device__ __forceinline__ void conv_warp(
    const GdpArgs& p, int slot, int row, int c_base, int lane, bf (&x)[T], uint4* st_smem, uint4* win_smem
) {
    if (slot < 0) {
#pragma unroll
        for (int t = 0; t < T; t++) x[t] = bf(0.f);
        return;
    }
    const int c = c_base + lane;
    const uint2 w2 = *reinterpret_cast<const uint2*>(p.conv_w + 4 * c);
    const bf* w = reinterpret_cast<const bf*>(&w2);

    const bool fast_layout = (
        p.st == 1 && p.sc == 3 && p.wt == 1 && p.ww == 1 && p.wc == (T + 2) &&
        ((p.ss & 7) == 0) && ((p.ws & 7) == 0)
    );
    if (fast_layout) {
        const uint4* st_g = reinterpret_cast<const uint4*>(p.state + int64_t(slot) * p.ss + c_base * 3);
        if (lane < 12) st_smem[lane] = st_g[lane];
        __syncwarp();
        bf* sm_st = reinterpret_cast<bf*>(st_smem);
        bf a = sm_st[lane * 3 + 0];
        bf b_st = sm_st[lane * 3 + 1];
        bf d = sm_st[lane * 3 + 2];

        constexpr int WSTRIDE = T + 2;
        bf* sm_win = reinterpret_cast<bf*>(win_smem);
        sm_win[lane * WSTRIDE + 0] = b_st;
        sm_win[lane * WSTRIDE + 1] = d;
#pragma unroll
        for (int t = 0; t < T; t++) {
            float res = float(a * w[0]) + float(b_st * w[1]) + float(d * w[2]) + float(x[t] * w[3]);
            a = b_st; b_st = d; d = x[t];
            sm_win[lane * WSTRIDE + 2 + t] = d;
            x[t] = bf(res * recip(1.f + __expf(-res)));
        }
        sm_st[lane * 3 + 0] = a;
        sm_st[lane * 3 + 1] = b_st;
        sm_st[lane * 3 + 2] = d;
        __syncwarp();

        uint4* win_g = reinterpret_cast<uint4*>(p.window + int64_t(row) * p.ws + c_base * WSTRIDE);
        if (lane < 4 * WSTRIDE) win_g[lane] = win_smem[lane];
        uint4* st_out = reinterpret_cast<uint4*>(p.state + int64_t(slot) * p.ss + c_base * 3);
        if (lane < 12) st_out[lane] = st_smem[lane];
        __syncwarp();
    } else {
        bf* s = p.state + int64_t(slot) * p.ss + c * p.sc;
        bf* win = p.window + int64_t(row) * p.ws + c * p.wc;
        bf a = s[0], b_st = s[p.st], d = s[2 * p.st];
        if (p.wt == p.ww) { win[0] = b_st; win[p.ww] = d; }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float res = float(a * w[0]) + float(b_st * w[1]) + float(d * w[2]) + float(x[t] * w[3]);
            a = b_st; b_st = d; d = x[t];
            if (p.wt != p.ww) { win[t * p.wt] = a; win[t * p.wt + p.ww] = b_st; }
            win[t * p.wt + 2 * p.ww] = d;
            x[t] = bf(res * recip(1.f + __expf(-res)));
        }
        s[0] = a; s[p.st] = b_st; s[2 * p.st] = d;
    }
}

// ============================================================================
// 1. Compact 512-thread mono (2 CTAs/SM, <=64 regs, 0 spills)
//    CS=false: GDP+MoE concurrency profile for B<=4
//    CS=true : High-B (B>=5) champion & low-L2-pollution GDP+MoE profile
// ============================================================================
template<int T, bool CS>
__global__ __launch_bounds__(512, 2)
void mono_sv1_512(GdpArgs p) {
    int h = blockIdx.x % 24, b = blockIdx.x / 24, i = threadIdx.x;
    int lane = i & 31, warp = i >> 5;
    __shared__ __align__(16) float kq[T][4][128];
    __shared__ float gates[T][4];
    __shared__ bf v[T][3][64], core[T][64];
    __shared__ __align__(16) uint4 st_smem[16][12];
    __shared__ __align__(16) uint4 win_smem[16][24];

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    int slot = p.slots[b], row = p.rows[b];
    int r = i >> 3, col = (i & 7) << 2;
    int offset = (h * 64 + r) * 128 + col;

    Vec<8, CS> s{};
    if (slot >= 0) s.load_gmem(p.ssm + int64_t(slot) * 196608 + offset);

    if (i < 4 * T) {
        int t = i >> 2, j = i & 3;
        float x = float(p.projected[(b * T + t) * 18528 + 18432 + j * 24 + h]);
        if (j == 3) {
            if (p.upper) x = float(bf(fminf(x, p.upper[h])));
            float z = x + p.dt[h];
            x = __expf(-__expf(p.logA[h]) * (z <= 20.f ? lg2a(1.f + __expf(z)) * 0.6931472f : z));
        } else x = recip(1.f + __expf(-x));
        gates[t][j] = x;
    }
    if (i < 192) {
        int c_base = ((i >> 6) * 24 + h) * 64 + ((i & 63) & ~31);
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; t++) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; t++) v[t][i >> 6][i & 63] = x[t];
    }
    {
        int c_base = 4608 + ((i >> 7) * 24 + h) * 128 + ((i & 127) & ~31);
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; t++) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; t++) kq[t][i >> 7][i & 127] = float(x[t]);
    }
    __syncthreads();

    if (warp < 4 * T) {
        int t = warp >> 2, j = warp & 3;
        float4& f = *reinterpret_cast<float4*>(&kq[t][j][lane * 4]);
        float a = f.x, d = f.z, z = f.y, e = f.w;
        float q = rsqrtf(reduce32((a * a + d * d) + (z * z + e * e)) + 1.e-6f) *
                  (j == 3 ? 0.08838834764831845f : 1.f);
        f = make_float4(a * q, z * q, d * q, e * q);
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < T; t++) {
        s.scale(gates[t][3]);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            Vec<8, CS> key; key.load_smem(&kq[t][j][col]);
            float delta = (float(v[t][j][r]) - s.dot(key)) * gates[t][j];
            s.update(delta, key);
        }
        Vec<8, CS> query; query.load_smem(&kq[t][3][col]);
        float y = s.dot(query);
        if (slot >= 0) s.store_gmem(p.scratch + (int64_t(row) * T + t) * 196608 + offset);
        if (!col) core[t][r] = bf(slot >= 0 ? y : 0.f);
    }
    __syncthreads();

    if (i < T * 32) {
        int t = i >> 5;
        int idx = h * 64 + lane * 2;
        const bf* zp = p.projected + (b * T + t) * 18528 + idx;
        float z0 = float(zp[0]), z1 = float(zp[1]);
        float x = float(core[t][lane * 2]) * (z0 * recip(1.f + __expf(-z0)));
        float y = float(core[t][lane * 2 + 1]) * (z1 * recip(1.f + __expf(-z1)));
        float q = rsqrtf(reduce32(x * x + y * y) * (1.f / 64.f) + p.eps);
        bf* a = p.core + (b * T + t) * 1536 + idx;
        a[0] = bf(x * q * float(p.norm_w[idx]));
        a[1] = bf(y * q * float(p.norm_w[idx + 1]));
    }
}

// ============================================================================
// 2. 736-thread 1-pass coalesced-conv mono (Standalone B<=4 champion, 0 spills)
// ============================================================================
template<int T>
__global__ __launch_bounds__(736)
void mono_sv1_736(GdpArgs p) {
    int h = blockIdx.x % 24, b = blockIdx.x / 24, i = threadIdx.x;
    int lane = i & 31, warp = i >> 5;
    __shared__ __align__(16) float kq[T][4][128];
    __shared__ float gates[T][4];
    __shared__ bf v[T][3][64], core[T][64];
    __shared__ __align__(16) uint4 st_smem[22][12];
    __shared__ __align__(16) uint4 win_smem[22][24];

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    int slot = p.slots[b], row = p.rows[b];
    int r = i >> 3, col = (i & 7) << 2;
    int offset = (h * 64 + r) * 128 + col;

    Vec<8, false> s{};
    if (i < 512 && slot >= 0) s.load_gmem(p.ssm + int64_t(slot) * 196608 + offset);

    if (i < 512) {
        int c_base = 4608 + ((i >> 7) * 24 + h) * 128 + ((i & 127) & ~31);
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; t++) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; t++) kq[t][i >> 7][i & 127] = float(x[t]);
    } else if (i < 704) {
        int vi = i - 512;
        int c_base = ((vi >> 6) * 24 + h) * 64 + ((vi & 63) & ~31);
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; t++) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; t++) v[t][vi >> 6][vi & 63] = x[t];
    } else if (i < 704 + 4 * T) {
        int g = i - 704;
        int t = g >> 2, j = g & 3;
        float x = float(p.projected[(b * T + t) * 18528 + 18432 + j * 24 + h]);
        if (j == 3) {
            if (p.upper) x = float(bf(fminf(x, p.upper[h])));
            float z = x + p.dt[h];
            x = __expf(-__expf(p.logA[h]) * (z <= 20.f ? lg2a(1.f + __expf(z)) * 0.6931472f : z));
        } else x = recip(1.f + __expf(-x));
        gates[t][j] = x;
    }
    __syncthreads();

    if (warp < 4 * T) {
        int t = warp >> 2, j = warp & 3;
        float4& f = *reinterpret_cast<float4*>(&kq[t][j][lane * 4]);
        float a = f.x, d = f.z, z = f.y, e = f.w;
        float q = rsqrtf(reduce32((a * a + d * d) + (z * z + e * e)) + 1.e-6f) *
                  (j == 3 ? 0.08838834764831845f : 1.f);
        f = make_float4(a * q, z * q, d * q, e * q);
    }
    __syncthreads();

    if (i < 512) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            s.scale(gates[t][3]);
#pragma unroll
            for (int j = 0; j < 3; j++) {
                Vec<8, false> key; key.load_smem(&kq[t][j][col]);
                float delta = (float(v[t][j][r]) - s.dot(key)) * gates[t][j];
                s.update(delta, key);
            }
            Vec<8, false> query; query.load_smem(&kq[t][3][col]);
            float y = s.dot(query);
            if (slot >= 0) s.store_gmem(p.scratch + (int64_t(row) * T + t) * 196608 + offset);
            if (!col) core[t][r] = bf(slot >= 0 ? y : 0.f);
        }
    }
    __syncthreads();

    if (i < T * 32) {
        int t = i >> 5;
        int idx = h * 64 + lane * 2;
        const bf* zp = p.projected + (b * T + t) * 18528 + idx;
        float z0 = float(zp[0]), z1 = float(zp[1]);
        float x = float(core[t][lane * 2]) * (z0 * recip(1.f + __expf(-z0)));
        float y = float(core[t][lane * 2 + 1]) * (z1 * recip(1.f + __expf(-z1)));
        float q = rsqrtf(reduce32(x * x + y * y) * (1.f / 64.f) + p.eps);
        bf* a = p.core + (b * T + t) * 1536 + idx;
        a[0] = bf(x * q * float(p.norm_w[idx]));
        a[1] = bf(y * q * float(p.norm_w[idx + 1]));
    }
}

// ============================================================================
// 3. Optional Split-V (SV=4) 2-kernel PDL pipeline (96 CTAs at B=1, zero cluster)
// ============================================================================
template<int T>
__global__ __launch_bounds__(192)
void k_prep_192t(GdpArgs p) {
    int sv = blockIdx.x & 3;
    int head_idx = blockIdx.x >> 2;
    int h = head_idx % 24, b = head_idx / 24;
    int i = threadIdx.x, lane = i & 31, warp = i >> 5;

    __shared__ __align__(16) uint4 st_smem[6][12];
    __shared__ __align__(16) uint4 win_smem[6][24];
    __shared__ float ss_warp[T][4];

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    int slot = p.slots[b], row = p.rows[b];

    if (i < 128) {
        int c_base = 4608 + (sv * 24 + h) * 128 + warp * 32;
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            p.kq_raw[((head_idx * T + t) * 4 + sv) * 128 + i] = x[t];
            float fx = float(x[t]);
            float s32 = reduce32(fx * fx);
            if (lane == 0) ss_warp[t][warp] = s32;
        }
    } else if (sv < 3) {
        int vi = i - 128;
        int c_base = (sv * 24 + h) * 64 + ((vi >> 5) * 32);
        int col_p = 1536 + c_base + lane;
        bf x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = p.projected[(b * T + t) * 18528 + col_p];
        conv_warp<T>(p, slot, row, c_base, lane, x, st_smem[warp], win_smem[warp]);
#pragma unroll
        for (int t = 0; t < T; ++t) p.v_buf[((head_idx * T + t) * 3 + sv) * 64 + vi] = x[t];
    } else if (i < 128 + 4 * T) {
        int gi = i - 128;
        int t = gi >> 2, j = gi & 3;
        float x = float(p.projected[(b * T + t) * 18528 + 18432 + j * 24 + h]);
        if (j == 3) {
            if (p.upper) x = float(bf(fminf(x, p.upper[h])));
            float z = x + p.dt[h];
            x = __expf(-__expf(p.logA[h]) * (z <= 20.f ? lg2a(1.f + __expf(z)) * 0.6931472f : z));
        } else x = recip(1.f + __expf(-x));
        p.g_buf[(head_idx * T + t) * 4 + j] = x;
    }
    __syncthreads();

    if (i < T) {
        float sum = (ss_warp[i][0] + ss_warp[i][1]) + (ss_warp[i][2] + ss_warp[i][3]);
        float scale = (sv == 3) ? 0.08838834764831845f : 1.f;
        p.kq_ss[(head_idx * T + i) * 4 + sv] = rsqrtf(sum + 1.e-6f) * scale;
    }
}

template<int T>
__global__ __launch_bounds__(128)
void k_rec_sv4_norm(GdpArgs p) {
    int sv = blockIdx.x & 3;
    int head_idx = blockIdx.x >> 2;
    int h = head_idx % 24, b = head_idx / 24;
    int i = threadIdx.x, lane = i & 31, warp = i >> 5;

    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();

    int slot = p.slots[b], row = p.rows[b];
    int r_local = i >> 3;
    int r = sv * 16 + r_local;
    int col = (i & 7) << 2;
    int offset = (h * 64 + r) * 128 + col;

    Vec<8, false> s{};
    if (slot >= 0) s.load_gmem(p.ssm + int64_t(slot) * 196608 + offset);

    __shared__ __align__(16) float kq[T][4][128];
    __shared__ __align__(16) bf v[T][3][64];
    __shared__ float gates[T][4];
    __shared__ bf core_local[T][16];

    const uint2* kq_g = reinterpret_cast<const uint2*>(p.kq_raw + head_idx * T * 512);
    const float* ss_g = p.kq_ss + head_idx * T * 4;
    float4* kq_s = reinterpret_cast<float4*>(&kq[0][0][0]);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int idx4 = t * 128 + i;
        float q = ss_g[t * 4 + (i >> 5)];
        uint2 raw = kq_g[idx4];
        const bf* bp = reinterpret_cast<const bf*>(&raw);
        kq_s[idx4] = make_float4(float(bp[0]) * q, float(bp[1]) * q, float(bp[2]) * q, float(bp[3]) * q);
    }

    const uint4* v_g = reinterpret_cast<const uint4*>(p.v_buf + head_idx * T * 192);
    uint4* v_s = reinterpret_cast<uint4*>(&v[0][0][0]);
    if (i < T * 24) v_s[i] = v_g[i];
    if (i < T * 4) (&gates[0][0])[i] = p.g_buf[head_idx * T * 4 + i];
    __syncthreads();

#pragma unroll
    for (int t = 0; t < T; ++t) {
        s.scale(gates[t][3]);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            Vec<8, false> key; key.load_smem(&kq[t][j][col]);
            float delta = (float(v[t][j][r]) - s.dot(key)) * gates[t][j];
            s.update(delta, key);
        }
        Vec<8, false> query; query.load_smem(&kq[t][3][col]);
        float y = s.dot(query);
        if (slot >= 0) s.store_gmem(p.scratch + (int64_t(row) * T + t) * 196608 + offset);
        if (!col) core_local[t][r_local] = bf(slot >= 0 ? y : 0.f);
    }
    __syncthreads();

    if (warp < ((T * 16 + 31) >> 5)) {
        float v2 = 0.f;
        if (i < T * 16) {
            int t = i >> 4, rl = i & 15;
            int idx = h * 64 + sv * 16 + rl;
            float zv = float(p.projected[(b * T + t) * 18528 + idx]);
            float val = float(core_local[t][rl]) * (zv * recip(1.f + __expf(-zv)));
            p.val_buf[(b * T + t) * 1536 + idx] = val;
            v2 = val * val;
        }
        float ps = reduce_width(v2, 16);
        if (i < T * 16 && (i & 15) == 0) p.ss_part[(head_idx * T + (i >> 4)) * 4 + sv] = ps;
    }
    __syncthreads();

    __shared__ int is_last;
    if (i == 0) {
        __threadfence();
        unsigned old = atomicAdd(&p.done_cnt[head_idx], 1u);
        is_last = (old == 3u) ? 1 : 0;
        if (old == 3u) p.done_cnt[head_idx] = 0u;
    }
    __syncthreads();

    if (is_last && warp < T) {
        int t = warp;
        float4 ss = __ldcg(reinterpret_cast<const float4*>(p.ss_part + (head_idx * T + t) * 4));
        float q = rsqrtf(((ss.x + ss.y) + (ss.z + ss.w)) * (1.f / 64.f) + p.eps);
        int idx = h * 64 + lane * 2;
        float2 vv = __ldcg(reinterpret_cast<const float2*>(p.val_buf + (b * T + t) * 1536 + idx));
        bf* op = p.core + (b * T + t) * 1536 + idx;
        op[0] = bf(vv.x * q * float(p.norm_w[idx]));
        op[1] = bf(vv.y * q * float(p.norm_w[idx + 1]));
    }
}

template<int T>
int dispatch_T(cudaStream_t stream, const GdpArgs& args, int batch, int vid) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;

    if (vid == 0) {
        cfg.gridDim = dim3(batch * 24); cfg.blockDim = dim3(512);
        return (int)cudaLaunchKernelEx(&cfg, mono_sv1_512<T, false>, args);
    }
    if (vid == 1) {
        cfg.gridDim = dim3(batch * 24); cfg.blockDim = dim3(512);
        return (int)cudaLaunchKernelEx(&cfg, mono_sv1_512<T, true>, args);
    }
    if (vid == 2) {
        cfg.gridDim = dim3(batch * 24); cfg.blockDim = dim3(736);
        return (int)cudaLaunchKernelEx(&cfg, mono_sv1_736<T>, args);
    }
    if (vid == 3) {
        cfg.gridDim = dim3(batch * 96); cfg.blockDim = dim3(192);
        int e = (int)cudaLaunchKernelEx(&cfg, k_prep_192t<T>, args);
        if (e) return e;
        cfg.gridDim = dim3(batch * 96); cfg.blockDim = dim3(128);
        return (int)cudaLaunchKernelEx(&cfg, k_rec_sv4_norm<T>, args);
    }
    return 999;
}

} // namespace ptx_gdp

extern "C" int mega_gdp_ptx(cudaStream_t stream, const GdpArgs* args, int batch, int T, int vid) {
    if (T == 4) return ptx_gdp::dispatch_T<4>(stream, *args, batch, vid);
    if (T == 3) return ptx_gdp::dispatch_T<3>(stream, *args, batch, vid);
    if (T == 2) return ptx_gdp::dispatch_T<2>(stream, *args, batch, vid);
    return 998;
}
'''
