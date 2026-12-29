// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
#include "final.cuh"
using namespace r4final;
template<bool Weighted> __global__ void fused(Args p){
 finish_tile<Weighted,true>(p,blockIdx.x,2*blockIdx.y);
 cudaTriggerProgrammaticLaunchCompletion();
}
template<bool Weighted> __global__ void stage(Args p){
 __shared__ float partial[2];
 cudaGridDependencySynchronize();
 norm64<Weighted>(p,blockIdx.x,p.scratch+blockIdx.x*768,partial);
 cudaTriggerProgrammaticLaunchCompletion();
}
template<int Rows> __global__ void up(Args p){
 Tile w=prefetch(p.up,blockIdx.x);
 cudaGridDependencySynchronize();
 project<Rows,768>(w,p.scratch,p.out,p.rows,blockIdx.x);
 cudaTriggerProgrammaticLaunchCompletion();
}
extern "C" int launch(const B*x,const float*a,const B*norm,const B*weight,B*out,B*scratch,const int*map,int m,float eps,cudaStream_t stream){
 Args p{x,a,norm,weight,out,scratch,map,m,eps};
 cudaLaunchAttribute attr{};
 attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
 attr.val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t c{};c.attrs=&attr;c.numAttrs=1;c.stream=stream;
 if(!scratch){
  c.gridDim=dim3(96,(m+1)/2);c.blockDim=128;
  return cudaLaunchKernelEx(&c,a?fused<true>:fused<false>,p);
 }
 c.gridDim=m;c.blockDim=64;
 auto e=cudaLaunchKernelEx(&c,a?stage<true>:stage<false>,p);
 if(e)return e;
 c.gridDim=384;c.blockDim=32;
 return cudaLaunchKernelEx(&c,m<=8?up<8>:up<16>,p);
}
