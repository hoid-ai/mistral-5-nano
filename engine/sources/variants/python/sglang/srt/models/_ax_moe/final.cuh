// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace r4final {
using B = __nv_bfloat16;
struct Args {
 const B *x; const float *a; const B *norm; const B *up;
 B *out; B *scratch; const int *map; int rows; float eps;
};
struct alignas(16) V { B x[16]; };
// Exactly two consecutive warps per row. norm64 may be called from a CTA
// containing more pairs; row is the global token index, dst is row-local.
// partial points at a unique pair of shared floats. All threads participate.
template<bool Weighted> __device__ __forceinline__ void norm64(Args p,int row,B *dst,float *partial) {
 int i = threadIdx.x%64, k=i*16;
 V val{}; V gamma{};
 bool active = i<48 && row<p.rows;
 if(active){
  gamma=*reinterpret_cast<const V*>(p.norm+k);
  if constexpr(Weighted){
   float z[16]={};
#pragma unroll
   for(int j=0;j<10;++j){
    int h=row*10+j;
    int t=p.map?p.map[h]:h;
    V b=*reinterpret_cast<const V*>(p.x+t*768+k);
    float f=p.a[h];
#pragma unroll
    for(int l=0;l<16;++l)z[l]=j==0?__fmul_rn(f,float(b.x[l])):__fmaf_rn(f,float(b.x[l]),z[l]);
   }
#pragma unroll
   for(int l=0;l<16;++l)val.x[l]=B(z[l]);
  } else val=*reinterpret_cast<const V*>(p.x+row*768+k);
 }
 float a=0,b=0;
#pragma unroll
 for(int j=0;j<16;j+=2){
  float e=float(val.x[j]),o=float(val.x[j+1]);
  a=fmaf(e,e,a);b=fmaf(o,o,b);
 }
 a+=b;
#pragma unroll
 for(int s=16;s;s>>=1)a+=__shfl_xor_sync(~0u,a,s);
 if(!(i&31))partial[i/32]=a;
 __syncthreads();
 if(active){
  float r=rsqrtf(fmaf(partial[0]+partial[1],1.f/768,p.eps));
#pragma unroll
  for(int j=0;j<16;++j)val.x[j]=B(float(val.x[j])*float(gamma.x[j])*r);
  *reinterpret_cast<V*>(dst+k)=val;
 }
}
struct Tile {uint4 v[24];};
__device__ __forceinline__ Tile prefetch(const B* packed,int col8){
 Tile w;
#pragma unroll
 for(int i=0;i<24;++i) w.v[i]=reinterpret_cast<const uint4*>(packed)[(col8*24+i)*32+(threadIdx.x&31)];
 return w;
}
// one warp per eight output features. Each lane group holds the two
// contiguous output columns from K-ascending 16x8x16 tensor core FMAs.
template<int Rows,int Stride> __device__ __forceinline__ void project(Tile &w,const B *x,B *out,int m,int col8){
 int g=(threadIdx.x&31)/4,d=threadIdx.x%4;
 float a=0,b=0,c=0,e=0;
 const unsigned *u=reinterpret_cast<const unsigned*>(x)+d;
 int r0=g<m?g:0,r1=Rows>8&&g+8<m?g+8:0;
#pragma unroll
 for(int i=0;i<48;++i){
  unsigned v0=u[r0*(Stride/2)+8*i],v2=u[r0*(Stride/2)+8*i+4];
  unsigned v1=Rows>8?u[r1*(Stride/2)+8*i]:0,v3=Rows>8?u[r1*(Stride/2)+8*i+4]:0;
  uint4 q=w.v[i/2];
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    :"+f"(a),"+f"(b),"+f"(c),"+f"(e):"r"(v0),"r"(v1),"r"(v2),"r"(v3),"r"(i%2?q.z:q.x),"r"(i%2?q.w:q.y));
 }
 auto dst=reinterpret_cast<__nv_bfloat162*>(out)+col8*4+d+1536*g;
 if(g<m)*dst=__floats2bfloat162_rn(a,b);
 if(Rows>8&&g+8<m)dst[1536*8]=__floats2bfloat162_rn(c,e);
}
// 128 threads per CTA; n in 0..95; m0 in 0,2,... . Preload independent
// projection weights before waiting for the routed expert results.
template<bool Weighted,bool PDL> __device__ __forceinline__ void finish_tile(Args p,int n,int m0){
 __shared__ __align__(16) B sm[2][784]; __shared__ float partial[4];
 int col8=n*4+threadIdx.x/32;
 Tile w=prefetch(p.up,col8);
 if constexpr(PDL)cudaGridDependencySynchronize();
 int r=threadIdx.x/64;
 norm64<Weighted>(p,m0+r,sm[r],partial+2*r);
 __syncthreads();
 project<2,784>(w,sm[0],p.out+3072*m0,min(2,p.rows-m0),col8);
}
}
