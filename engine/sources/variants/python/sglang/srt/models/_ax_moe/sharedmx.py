# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""TP1 low-M MXFP8 shared MLP. CUDA PDL, 1 CTA per small group of scales."""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import _mx_e8m0_from_amax


@triton.jit
def _mx_small(X,Q,S,limit,invlim, K:tl.constexpr, B:tl.constexpr, ACT:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//(K//B)
    col=pid%(K//B)
    i=pid*B+tl.arange(0,B)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    x=tl.load(X+i).to(tl.float32)
    if ACT:
        # Keep both BF16 round trips; use libdevice rather than tanh.approx.
        v=limit*tl.extra.cuda.libdevice.tanh(x*invlim)
        v=tl.maximum(0.,v.to(tl.bfloat16).to(tl.float32),tl.PropagateNan.ALL)
        x=(v*v).to(tl.bfloat16).to(tl.float32)
    z=tl.reshape(x,(B//32,32))
    s,inv=_mx_e8m0_from_amax(tl.max(tl.abs(z),1))
    q=tl.reshape(z*inv[:,None],(B,))
    tl.store(Q+i,q.to(tl.float8e4nv))
    g=col*(B//32)+tl.arange(0,B//32)
    tl.store(S+g//4*512+row*16+g%4,s.to(tl.uint8))


def produce(x,limit=None,b=128,w=1):
    m,k=x.shape
    assert m<=32 and x.is_contiguous() and x.dtype==torch.bfloat16 and k%b==0
    q=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    # Padded rows have no live outputs; no memset on the graph path.
    s=torch.empty(k*4,dtype=torch.uint8,device=x.device)
    a=float(limit) if limit is not None else 1.
    _mx_small[(m*k//b,)](x,q,s,a,1./a,k,b,limit is not None,num_warps=w,launch_pdl=True)
    return Mxfp8SwizzledInput(q,s)


def shared_forward(mlp,x,skip_all_reduce=False,pack_input=True):
    x,_=mlp.up_proj(produce(x) if pack_input else x)
    return mlp.down_proj(produce(x,mlp.clamp_value),skip_all_reduce=skip_all_reduce)[0]


def eligible(mlp,x,max_rows=16):
    from sglang.srt.layers.quantization.mxfp8_input import (
        accepts_mxfp8_swizzled_input, batch_invariant_or_deterministic,
    )
    return (mlp.fuse_activation and isinstance(x,torch.Tensor) and x.ndim==2
            and 0<x.shape[0]<=min(max_rows,32) and x.shape[1]==3072
            and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and mlp.up_proj.weight.shape==(4096,3072)
            and mlp.down_proj.weight.shape==(3072,4096)
            and accepts_mxfp8_swizzled_input(mlp.up_proj)
            and accepts_mxfp8_swizzled_input(mlp.down_proj)
            and not batch_invariant_or_deterministic())
