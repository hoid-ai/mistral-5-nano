// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
#include "fi_group.cuh"
#include "router_grouped.cuh"
namespace rt4 {
template<int B> __global__ __launch_bounds__(192) void proj(Args a){
 asm volatile("griddepcontrol.wait;":::"memory");
 asm volatile("griddepcontrol.launch_dependents;");
 project<B>(a,blockIdx.x);
}
template<bool S> __global__ void finish_all(Args a){
 asm volatile("griddepcontrol.wait;":::"memory");
 asm volatile("griddepcontrol.launch_dependents;");
 __shared__ int winners[40];
 bool group=a.m>1 && a.m<=4 && blockIdx.x==0;
 finish_impl<S>(a,blockIdx.x*4+threadIdx.x/32,group?winners:nullptr);
 if(group) fi_group(winners,a.metadata,a.m);
}
extern "C" int router4(Args a,cudaStream_t stream,int mode){
 cudaLaunchAttribute attr{};
 attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
 attr.val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg{};
 cfg.stream=stream;cfg.attrs=&attr;cfg.numAttrs=1;
 cfg.gridDim=dim3(320);cfg.blockDim=dim3(192);
 if(mode!=2){
   auto fn=a.m<=1?proj<1>:a.m<=2?proj<2>:a.m<=8?proj<8>:proj<16>;
   int r=cudaLaunchKernelEx(&cfg,fn,a);if(r||mode==1)return r;
 }
 cfg.gridDim=dim3((25*a.m+3)/4);cfg.blockDim=dim3(128);
 return cudaLaunchKernelEx(&cfg,a.m<=2?finish_all<false>:finish_all<true>,a);
}
}
