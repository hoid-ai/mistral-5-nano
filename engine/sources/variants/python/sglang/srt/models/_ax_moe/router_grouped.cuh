// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
// Fixed-shape Blackwell Mistral 5 projections. Summation order follows
// SGLang 18d1810b tiny_gemm/{simt,mma}.cuh, in particular 6 warps x 4
// splits on B300 and fresh MMA accumulators for each 64-wide chunk.
#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
namespace rt4 {
using bf16 = __nv_bfloat16;
struct Args {
 const bf16 *x,*gate,*latent;
 const float *bias;
 float *tmp,*weights;
 int *ids;
 unsigned char *q,*s;
 float scale;
 int m;
 int *metadata;
};
using u = unsigned;
struct alignas(32) Vec {u v[8];};
__device__ __forceinline__ Vec vec(const bf16 *ptr){return *reinterpret_cast<const Vec*>(ptr);}
constexpr u mask=0xffffffffu;
__device__ __forceinline__ float sum6(const float *p,int stride){
 float v=p[0];
 #pragma unroll
 for(int i=1;i<6;i++)v=__fadd_rn(v,p[i*stride]);
 return v;
}
template<int B>
__device__ __forceinline__ void project(Args a,int cta){
 int t=threadIdx.x,w=t/32,l=t%32;
 const bf16 *mat=cta<128?a.gate:a.latent;
 mat+=(cta<128?cta:cta-128)*4*3072;
 if constexpr(B<=2){
   Vec wt[4],x[B];
   #pragma unroll
   for(int j=0;j<4;j++) wt[j]=vec(mat+j*3072+t*16);
   #pragma unroll
   for(int i=0;i<B;i++) x[i]=vec(a.x+i*3072+t*16);
   __shared__ __align__(16) float sm[6][4*B];
   #pragma unroll
   for(int i=0;i<4*B;i++){
     float v=0;
     #pragma unroll
     for(int k=0;k<16;k++){
       unsigned short aa=x[i/4].v[k/2]>>(16*(k%2)),bb=wt[i%4].v[k/2]>>(16*(k%2));
       asm("fma.rn.f32.bf16 %0,%1,%2,%0;":"+f"(v):"h"(aa),"h"(bb));
     }
     #pragma unroll
     for(int j=16;j;j>>=1) v=__fadd_rn(v,__shfl_xor_sync(mask,v,j));
     if(l==0)sm[w][i]=v;
   }
   __syncthreads();
   if(t<4*B)a.tmp[(t/4)*1280+4*cta+t%4]=sum6(sm[0]+t,4*B);
 }else{
   constexpr int N=B/8;
   int g=l/4,h=l%4,rank=cta%4,chunk=rank*768+w*128+h*16;
   mat-=rank*4*3072;
   Vec wt[2][2],x[2][N];
   #pragma unroll
   for(int c=0;c<2;c++){
     #pragma unroll
     for(int j=0;j<2;j++)wt[c][j]=vec(mat+(g+8*j)*3072+chunk+c*64);
     #pragma unroll
     for(int i=0;i<N;i++)x[c][i]=vec(a.x+min(a.m-1,g+8*i)*3072+chunk+c*64);
   }
   __shared__ __align__(16) float sm[6][128*N];
   #pragma unroll
   for(int i=0;i<N;i++){
     float acc[2][4]={};
     #pragma unroll
     for(int c=0;c<2;c++){
       #pragma unroll
       for(int k=0;k<8;k+=2){
         auto &d=acc[c];
         asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
           :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
           :"r"(wt[c][0].v[k]),"r"(wt[c][1].v[k]),"r"(wt[c][0].v[k+1]),"r"(wt[c][1].v[k+1]),"r"(x[c][i].v[k]),"r"(x[c][i].v[k+1]));
       }
     }
     float4 val;
     #pragma unroll
     for(int j=0;j<4;j++)reinterpret_cast<float*>(&val)[j]=acc[0][j]+acc[1][j];
     reinterpret_cast<float4*>(sm[w])[32*i+l]=val;
   }
   __syncthreads();
   for(int z=t;z<128*N;z+=192){
     int row=z/128*8+(z/4)%4*2+z%2;
     int col=cta/4*16+z/16%8+z/2%2*8;
     if(row<a.m)a.tmp[(row*4+rank)*1280+col]=sum6(sm[0]+z,128*N);
   }
 }
}
__device__ __forceinline__ float sigmoid(float x){
 float e;
 asm("ex2.approx.f32 %0,%1;":"=f"(e):"f"(-1.4426950408889634f*x));
 return __fdividef(1.f,1.f+e);
}
template<bool SPLIT>
__device__ __forceinline__ float load(const float* base,int i){
 float v=base[i];
 if constexpr(SPLIT){
   #pragma unroll
   for(int j=1;j<4;j++)v=__fadd_rn(v,base[1280*j+i]);
 }
 return v;
}
template<bool SPLIT>
__device__ __forceinline__ void finish_impl(Args a,int warp,int* winners=nullptr){
 int lane=threadIdx.x%32;
 constexpr int stride=SPLIT?5120:1280;
 if(warp<a.m){
   int row=warp;
   const float* p=a.tmp+row*stride;
   int scores[16];float prob[16];
   #pragma unroll
   for(int j=0;j<16;j++){
     int id=lane+32*j;
     float x=load<SPLIT>(p,id);
     prob[j]=sigmoid(x);
     float key=prob[j]+a.bias[id];
     int b=__float_as_int(isnan(key)?CUDART_INF_F:key);
     scores[j]=b<0?b^0x7fffffff:b;
   }
   int winner=0;float val=0;
   #pragma unroll
   for(int k=0;k<10;k++){
     int mx=scores[0];
     #pragma unroll
     for(int j=1;j<16;j++)mx=max(mx,scores[j]);
     mx=__reduce_max_sync(mask,mx);
     int id=512;float v=0;
     #pragma unroll
     for(int j=15;j>=0;j--){
       if(scores[j]==mx){id=lane+32*j;v=prob[j];}
     }
     int best=__reduce_min_sync(mask,id);
     float value=__shfl_sync(mask,v,best%32);
     if(lane==k){winner=best;val=value;}
     #pragma unroll
     for(int j=0;j<16;j++)if(lane+32*j==best)scores[j]=(-2147483647-1);
   }
   float sum=val;
   #pragma unroll
   for(int j=8;j;j>>=1)sum+=__shfl_xor_sync(mask,sum,j);
   if(lane<10){a.ids[10*row+lane]=winner; if(winners) winners[10*row+lane]=winner; a.weights[10*row+lane]=__fdividef(val,sum+1e-20f)*a.scale;}
 }else if(warp<25*a.m){
   int group=warp-a.m,row=group/24,col=group%24*32+lane;
   float v=__bfloat162float(__float2bfloat16_rn(load<SPLIT>(a.tmp+row*stride,512+col)));
   float mx=__int_as_float(__reduce_max_sync(mask,__float_as_int(fabsf(v))));
   int sf=(__float_as_uint(mx*(1.f/448.f))+0x7fffff)>>23;
   float inv=__uint_as_float((254-min(sf,254))<<23);
   a.q[group*32+lane]=__nv_cvt_float_to_fp8(v*inv,__NV_SATFINITE,__NV_E4M3);
   if(lane==0)a.s[group]=sf;
 }
}
__device__ __forceinline__ void finish(Args a,int warp){
 if(a.m<=2)finish_impl<false>(a,warp);else finish_impl<true>(a,warp);
}
}
