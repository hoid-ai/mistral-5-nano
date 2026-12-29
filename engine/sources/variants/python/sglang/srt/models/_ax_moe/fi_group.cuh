// Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
// Copyright 2026 Hoid Inc
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
// For M=2..4, top-10 unique within each row. All threads of a CTA (>=64,
// whole warps) call after writing winners in shared memory. Each expert
// gets one route tile; the tile order is order of first occurrence.
__device__ __forceinline__ void fi_group(const int *winners,int *out,int m){
  __shared__ unsigned leaders[2];
  __syncthreads();
  int i=threadIdx.x, n=m*10;
  {
    int id=i<n?winners[i]:-1;
    unsigned lo=0,hi=0;
    #pragma unroll
    for(int j=0;j<40;j++){
      bool same=j<n && winners[j]==id;
      if(j<32) lo |= unsigned(same)<<(j%32);
      else hi |= unsigned(same)<<(j%32);
    }
    bool first=(lo?__ffs(lo)-1:31+__ffs(hi))==i && i<n;
    unsigned mask=__ballot_sync(0xffffffffu,first);
    if(i<64 && i%32==0)leaders[i/32]=mask;
    // All participants need the two ballots, including those in warp 1.
    __syncthreads();
    unsigned a=leaders[0],b=leaders[1];
    if(i==0)out[760]=__popc(a)+__popc(b);
    if(i<n){
      int tile=lo?__popc(a & ((lo & -lo)-1)):__popc(a)+__popc(b & ((hi & -hi)-1));
      unsigned prior=(1u<<(i%32))-1;
      int rank=i<32?__popc(lo&prior):__popc(lo)+__popc(hi&prior);
      if(first){out[tile]=id;out[40+tile]=16*tile+__popc(lo)+__popc(hi);}
      out[80+i]=16*tile+rank;
      out[120+16*tile+rank]=i;
    }
  }
}
