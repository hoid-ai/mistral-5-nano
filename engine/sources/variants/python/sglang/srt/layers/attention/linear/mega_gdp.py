# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""GDP verify-chain acceleration, Mistral 5 Nano TP1, sm103."""
import ctypes as C
import functools
import os
from pathlib import Path
import subprocess
import tempfile

import torch


class Args(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in (
        'wi wo hidden projected core out slots rows state window w upper logA dt '
        'kq gates v ssm scratch norm').split()] + [
        (k, C.c_int) for k in 'ss sc st ws wt wc ww'.split()] + [('eps', C.c_float)]


@functools.cache
def library():
    with tempfile.TemporaryDirectory(prefix='ax-gdp-') as d:
        cu = Path(d) / 'mega.cu'
        cu.write_text(SOURCE)
        so = Path(d) / 'mega.so'
        subprocess.run(['nvcc', '-arch=sm_103a', '-std=c++17', '-O3',
                        '--shared', '-Xcompiler=-fPIC', '--cudart=shared', str(cu), '-o', str(so)], check=True)
        lib = C.CDLL(str(so))
        lib.mega.argtypes = [C.c_void_p, C.POINTER(Args), C.c_int, C.c_int]
        return lib


def run(mixer, hidden, cache, slots, rows, *, mode=1, projected=None):
    layer = mixer.attn
    nt = hidden.shape[0]
    b = nt//4
    assert b*4 == nt and b and mode == 1
    state = cache.conv[0]
    win = cache.intermediate_conv_window[0]
    ssm = cache.temporal
    scratch = cache.intermediate_ssm
    assert hidden.shape == (nt,3072) and hidden.is_contiguous()
    assert ssm.shape[1:] == (24,64,128) and scratch.shape[1:] == (4,24,64,128)
    assert ssm.is_contiguous() and scratch.is_contiguous(), (ssm.stride(),scratch.stride())
    assert ssm.dtype == scratch.dtype == torch.float32
    assert state.shape[1:] == (16896,3) and win.shape[1:] == (4,16896,3)
    assert layer.conv_weights.shape == (16896,4) and layer.conv_weights.is_contiguous()
    assert layer.conv_weights.dtype == state.dtype == win.dtype == hidden.dtype == torch.bfloat16
    assert slots.dtype == rows.dtype == torch.int32 and slots.is_contiguous() and rows.is_contiguous()
    assert slots.numel()>=b and rows.numel()>=b
    assert layer.dt_bias.dtype == layer.A_log.dtype == torch.float32
    assert layer.decay_upper is None or layer.decay_upper.dtype == torch.float32
    assert mixer.norm.weight.dtype == torch.bfloat16 and mixer.norm.weight.numel()==1536
    wi = wo = out = None
    if projected is None:
        projected,_ = mixer.in_proj(hidden)
    assert projected.is_contiguous() and projected.shape == (nt,18528) and projected.dtype==torch.bfloat16
    core = hidden.new_empty((nt,1536))
    tensors = (wi, wo, hidden, projected, core, out, slots, rows, state, win, layer.conv_weights,
               layer.decay_upper, layer.A_log, layer.dt_bias, None, None, None,
               ssm, scratch, mixer.norm.weight)
    args = Args(*(t.data_ptr() if t is not None else 0 for t in tensors),
                *state.stride(), *win.stride(), mixer.norm.eps)
    err = library().mega(torch.cuda.current_stream().cuda_stream, C.byref(args), b, mode)
    if err:
        raise RuntimeError(f'GDP CUDA error: {err}')
    if out is None:
        out,_ = mixer.out_proj(core,skip_all_reduce=True)
    return out


_seen = set()


def try_verify(mixer, hidden, batch):
    if (not batch.forward_mode.is_target_verify() or not mixer.fused_gdp
            or batch.spec_info.draft_token_num != 4 or hidden.shape[0] not in (4,8,16)):
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend, select_verify_intermediate_state_indices
    be = getattr(get_attn_backend(), 'linear_attn_backend', None)
    if not isinstance(be, GDPAttnBackend) or not be.fused_gdp or be.forward_metadata.retrieve_parent_token is not None:
        return None
    slots = be.forward_metadata.mamba_cache_indices
    if slots.dtype != torch.int32:
        return None
    rows = select_verify_intermediate_state_indices(
        be.verify_intermediate_state_indices, batch.req_pool_indices,
        lambda: slots[:hidden.shape[0]//4]>=0, be.req_to_token_pool.size)
    mode = 1
    if hidden.shape[0] not in _seen:
        _seen.add(hidden.shape[0])
        print('AX_GDP verify',hidden.shape[0],'mode',mode,flush=True)
    return run(mixer, hidden, be.state_layer_cache(mixer.attn.layer_id), slots, rows, mode=mode)


SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf=__nv_bfloat16;
struct Args {
 const bf *wi,*wo,*hidden;
 bf *projected,*core,*out;
 const int *slots,*rows;
 bf *state,*window;
 const bf *w;
 const float *upper,*logA,*dt;
 float *kq,*gates;
 bf *v;
 const float *ssm;
 float *scratch;
 const bf *norm;
 int ss,sc,st,ws,wt,wc,ww;
 float eps;
};
namespace gp {
__device__ __forceinline__ float reduce(float x){
 #pragma unroll
 for(int i=16;i;i>>=1) x+=__shfl_xor_sync(~0u,x,i);
 return x;
}
__device__ __forceinline__ float recip(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float lg(float x){float y;asm("lg2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
}
__device__ __forceinline__ void conv(const Args &p,int seq,int col,bf (&x)[4]){
 const int c=col-1536;
 if(unsigned(c)>=16896u)return;
 int slot=p.slots[seq];
 if(slot<0){
  #pragma unroll
  for(int i=0;i<4;i++) x[i]=bf(0.f);
  return;
 }
 bf *s=p.state+int64_t(slot)*p.ss+c*p.sc;
 bf *win=p.window+int64_t(p.rows[seq])*p.ws+c*p.wc;
 bf a=s[0],b=s[p.st],d=s[2*p.st];
 const uint2 w2=*reinterpret_cast<const uint2*>(p.w+4*c);
 const bf *w=reinterpret_cast<const bf*>(&w2);
 if(p.wt==p.ww){win[0]=b;win[p.ww]=d;}
 #pragma unroll
 for(int t=0;t<4;t++){
  float res=float(a*w[0])+float(b*w[1])+float(d*w[2])+float(x[t]*w[3]);
  a=b;b=d;d=x[t];
  if(p.wt!=p.ww){win[t*p.wt]=a;win[t*p.wt+p.ww]=b;}
  win[t*p.wt+2*p.ww]=d;
  x[t]=bf(res/(1.f+__expf(-res)));
 }
 s[0]=a;s[p.st]=b;s[2*p.st]=d;
}
namespace gp {

}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// FP32 recurrent GDP for TP1/24 heads. Input Q already includes 1/sqrt(128).
// The eight-lane specialization reproduces FlashInfer 0.7.8's Blackwell
// verify reduction tree (cake_gdp_27eb88658ee4bdc4ae35). Four F32s per
// transaction, columns 32 apart; even and odd accumulators then XOR 1,2,4.
namespace gdp_update {
using bf = __nv_bfloat16;
constexpr int H = 24, T = 4, V = 64, K = 128, STATE = H * V * K;

__device__ __forceinline__ float2 madd(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
    long long x = __double_as_longlong(*reinterpret_cast<double*>(&a));
    long long y = __double_as_longlong(*reinterpret_cast<double*>(&b));
    long long z = __double_as_longlong(*reinterpret_cast<double*>(&c));
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(z) : "l"(x), "l"(y), "l"(z));
    return *reinterpret_cast<float2*>(&z);
#else
    return make_float2(__fmaf_rn(a.x,b.x,c.x), __fmaf_rn(a.y,b.y,c.y));
#endif
}

template<int L> struct Vec {
    static constexpr int N = K / (4*L);
    float4 a[N];
    __device__ __forceinline__ void load(const float* p) {
#pragma unroll
        for (int i=0; i<N; i++) a[i] = reinterpret_cast<const float4*>(p)[L*i];
    }
    __device__ __forceinline__ void store(float* p) const {
#pragma unroll
        for (int i=0; i<N; i++) reinterpret_cast<float4*>(p)[L*i] = a[i];
    }
    __device__ __forceinline__ void scale(float d) {
#pragma unroll
        for (int i=0; i<N; i++) {
            auto& t = a[i];
            t.x *= d; t.y *= d; t.z *= d; t.w *= d;
        }
    }
    __device__ __forceinline__ float dot(const Vec& b) const {
        float2 sum = make_float2(0,0);
#pragma unroll
        for (int i=0; i<N; i++) {
            const auto t=a[i], u=b.a[i];
            sum = madd(make_float2(t.x,t.y), make_float2(u.x,u.y), sum);
            sum = madd(make_float2(t.z,t.w), make_float2(u.z,u.w), sum);
        }
        float s = sum.x + sum.y;
#pragma unroll
        for (int j=1; j<L; j*=2) s += __shfl_xor_sync(0xffffffffu,s,j);
        return s;
    }
    __device__ __forceinline__ void update(float d, const Vec& b) {
        auto delta = make_float2(d,d);
#pragma unroll
        for (int i=0; i<N; i++) {
            auto t=a[i], u=b.a[i];
            auto x=madd(make_float2(u.x,u.y), delta, make_float2(t.x,t.y));
            auto z=madd(make_float2(u.z,u.w), delta, make_float2(t.z,t.w));
            a[i] = make_float4(x.x,x.y,z.x,z.y);
        }
    }
};

}


namespace gp {
// One 16-warp CTA per sequence/head. Keep all intermediate tensors in
// shared memory; every warp owns four V state rows, every eight lanes
// evaluate one Householder recurrence. Each rejection step writes scratch.
__global__ __launch_bounds__(512) void mono_small(Args p){
 int h=blockIdx.x%24,b=blockIdx.x/24,i=threadIdx.x;
 __shared__ __align__(16) float kq[4][4][128],gates[4][4];
 __shared__ bf v[4][3][64],core[4][64];
 int lane=i%32,warp=i/32;
 cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();
 int slot=p.slots[b],row=p.rows[b];
 int r=i/8,col=(i%8)*4,offset=(h*64+r)*128+col;
 gdp_update::Vec<8> s{};
 if(slot>=0)s.load(p.ssm+int64_t(slot)*196608+offset);
 if(i<16){
  int t=i/4,j=i%4;
  float x=float(p.projected[(b*4+t)*18528+18432+j*24+h]);
  if(j==3){
   if(p.upper)x=float(bf(fminf(x,p.upper[h])));
   float z=x+p.dt[h];
   x=__expf(-__expf(p.logA[h])*(z<=20.f?lg(1.f+__expf(z))*0.6931472f:z));
  }else x=recip(1.f+__expf(-x));
  gates[t][j]=x;
 }
 if(i<192){
  int c=1536+((i/64)*24+h)*64+i%64;
  bf x[4];
  #pragma unroll
  for(int t=0;t<4;t++)x[t]=p.projected[(b*4+t)*18528+c];
  conv(p,b,c,x);
  #pragma unroll
  for(int t=0;t<4;t++)v[t][i/64][i%64]=x[t];
 }
 int c=6144+((i/128)*24+h)*128+i%128;
 bf x[4];
 #pragma unroll
 for(int t=0;t<4;t++)x[t]=p.projected[(b*4+t)*18528+c];
 conv(p,b,c,x);
 #pragma unroll
 for(int t=0;t<4;t++)kq[t][i/128][i%128]=float(x[t]);
 __syncthreads();
 {
  int t=warp/4,j=warp%4;
  float4 &f=*reinterpret_cast<float4*>(&kq[t][j][lane*4]);
  float a=f.x,d=f.z,z=f.y,e=f.w;
  float q=rsqrtf(reduce((a*a+d*d)+(z*z+e*e))+1.e-6f)*(j==3?0.08838834764831845f:1.f);
  f=make_float4(a*q,z*q,d*q,e*q);
 }
 __syncthreads();
 #pragma unroll
 for(int t=0;t<4;t++){
  s.scale(gates[t][3]);
  #pragma unroll
  for(int j=0;j<3;j++){
   gdp_update::Vec<8> key;key.load(&kq[t][j][col]);
   float delta=(float(v[t][j][r])-s.dot(key))*gates[t][j];
   s.update(delta,key);
  }
  gdp_update::Vec<8> query;query.load(&kq[t][3][col]);
  float y=s.dot(query);
  if(slot>=0)s.store(p.scratch+(int64_t(row)*4+t)*196608+offset);
  if(!col)core[t][r]=bf(slot>=0?y:0.f);
 }
 __syncthreads();
 if(i<128){
  int t=i/32;
  int idx=h*64+lane*2;
  const bf *z=p.projected+(b*4+t)*18528+idx;
  float x=float(core[t][lane*2])*(float(z[0])*recip(1.f+__expf(-float(z[0]))));
  float y=float(core[t][lane*2+1])*(float(z[1])*recip(1.f+__expf(-float(z[1]))));
  float q=rsqrtf(reduce(x*x+y*y)/64+p.eps);
  bf *a=p.core+(b*4+t)*1536+idx;
  a[0]=bf(x*q*float(p.norm[idx]));a[1]=bf(y*q*float(p.norm[idx+1]));
 }
}
}
namespace gp {
// One 23-warp CTA per sequence/head. 16 warps prepare K,Q; 6 prepare V;
// one warp computes gates concurrently. After the barrier the first 16 warps
// own four V state rows each, every eight lanes evaluate one recurrence.
// Each speculative step writes scratch, never the live temporal state.
__global__ __launch_bounds__(736) void mono(Args p){
 int h=blockIdx.x%24,b=blockIdx.x/24,i=threadIdx.x;
 __shared__ __align__(16) float kq[4][4][128],gates[4][4];
 __shared__ bf v[4][3][64],core[4][64];
 int lane=i%32,warp=i/32;
 
 cudaGridDependencySynchronize();cudaTriggerProgrammaticLaunchCompletion();
 int slot=p.slots[b],row=p.rows[b];
 int r=i/8,col=(i%8)*4,offset=(h*64+r)*128+col;
 gdp_update::Vec<8> s{};
 if(i<512&&slot>=0)s.load(p.ssm+int64_t(slot)*196608+offset);
 if(i>=704&&i<720){
  int t=(i-704)/4,j=i%4;
  float x=float(p.projected[(b*4+t)*18528+18432+j*24+h]);
  if(j==3){
   if(p.upper)x=float(bf(fminf(x,p.upper[h])));
   float z=x+p.dt[h];
   x=__expf(-__expf(p.logA[h])*(z<=20.f?lg(1.f+__expf(z))*0.6931472f:z));
  }else x=recip(1.f+__expf(-x));
  gates[t][j]=x;
 }
 else if(i<704){
  int base=i<512?6144+((i/128)*24+h)*128+i%128:1536+(((i-512)/64)*24+h)*64+i%64;
  bf x[4];
  #pragma unroll
  for(int t=0;t<4;t++)x[t]=p.projected[(b*4+t)*18528+base];
  conv(p,b,base,x);
  #pragma unroll
  for(int t=0;t<4;t++){
   if(i<512)kq[t][i/128][i%128]=float(x[t]);
   else v[t][(i-512)/64][i%64]=x[t];
  }
 }
 __syncthreads();
 if(i<512){
  int t=warp/4,j=warp%4;
  float4 &f=*reinterpret_cast<float4*>(&kq[t][j][lane*4]);
  float a=f.x,d=f.z,z=f.y,e=f.w;
  float q=rsqrtf(reduce((a*a+d*d)+(z*z+e*e))+1.e-6f)*(j==3?0.08838834764831845f:1.f);
  f=make_float4(a*q,z*q,d*q,e*q);
 }
 __syncthreads();
 if(i<512){
 #pragma unroll
 for(int t=0;t<4;t++){
  s.scale(gates[t][3]);
  #pragma unroll
  for(int j=0;j<3;j++){
   gdp_update::Vec<8> key;key.load(&kq[t][j][col]);
   float delta=(float(v[t][j][r])-s.dot(key))*gates[t][j];
   s.update(delta,key);
  }
  gdp_update::Vec<8> query;query.load(&kq[t][3][col]);
  float y=s.dot(query);
  if(slot>=0)s.store(p.scratch+(int64_t(row)*4+t)*196608+offset);
  if(!col)core[t][r]=bf(slot>=0?y:0.f);
 }
 }
 __syncthreads();
 if(i<128){
  int t=i/32;
  int idx=h*64+lane*2;
  const bf *z=p.projected+(b*4+t)*18528+idx;
  float x=float(core[t][lane*2])*(float(z[0])*recip(1.f+__expf(-float(z[0]))));
  float y=float(core[t][lane*2+1])*(float(z[1])*recip(1.f+__expf(-float(z[1]))));
  float q=rsqrtf(reduce(x*x+y*y)/64+p.eps);
  bf *a=p.core+(b*4+t)*1536+idx;
  a[0]=bf(x*q*float(p.norm[idx]));a[1]=bf(y*q*float(p.norm[idx+1]));
 }
}
}
extern "C" int mega(cudaStream_t stream,Args *args,int batch,int mode){
 cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg{};cfg.gridDim=batch*24;cfg.blockDim=736;cfg.stream=stream;cfg.attrs=&attr;cfg.numAttrs=1;
 if(batch==1){cfg.blockDim=512;return cudaLaunchKernelEx(&cfg,gp::mono_small,*args);}
 return cudaLaunchKernelEx(&cfg,gp::mono,*args);
}


'''
