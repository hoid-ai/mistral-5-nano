# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano TP1, SM103, W4A8 swap-AB, PDL and deterministic reduction.
Direct composition of FlashInfer 0.7.8 grouped GEMMs. Contract: router
provides 10 unique valid IDs per row. Warm M=1 once before graph capture.
"""
import functools
import torch
from flashinfer.fused_moe.cute_dsl.fused_moe import ActivationType, moe_sort, moe_unpermute
from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import launch_gather_gemm, launch_finalize_gemm

@functools.lru_cache(None)
def _static(device, tile):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm singleton FI metadata before capture')
    i = torch.arange(10, device=device, dtype=torch.int32)
    inv = (i * tile).view(1,10)
    perm = torch.zeros(10 * tile, device=device, dtype=torch.int32)
    perm[::tile] = i
    result = inv.flatten()+1, inv, perm, torch.tensor([10],device=device,dtype=torch.int32)
    torch.cuda.current_stream(device).synchronize()
    return result

def routes(ids, weights, tile, meta):
    m=ids.shape[0]
    if m==1:
        return (ids.view(-1), *_static(ids.device,tile))
    if meta is not None and tile==16 and m<=4:
        assert meta.numel()>=764 and meta.is_contiguous() and meta.dtype==torch.int32
        meta=meta.flatten()
        return meta[:10*m],meta[40:40+10*m],meta[80:80+10*m].view(m,10),meta[120:120+160*m],meta[760:761]
    e,l,inv,perm,_,count=moe_sort(ids,weights,512,10,tile_tokens_dim=tile,enable_pdl=True)
    return e,l,inv,perm,count

def plan(m):
    # SM103 TP1 swap-AB channel and K tiles; 112/84 static worker caps in dispatch.py.
    a,b,k1,k2={1:(128,128,8,8),2:(128,128,4,4),4:(128,128,8,4),8:(256,128,4,4),16:(512,256,4,4)}[1<<(m-1).bit_length()]
    stage=lambda v: ((v,16),(2 if v>=256 else 1,1),False)
    return (16,stage(a),stage(b),(k1,k2),False)

def run(wrapper,q,s,ids,weights,w1,s1,a1,scale,w2,s2,a2,*,tactic=None,meta=None,reduce=True,sms=(None,None)):
    m=q.size(0)
    assert 1<=m<=16 and ids.shape==(m,10) and ids.dtype==torch.int32 and ids.is_contiguous()
    assert scale is None and weights.shape==ids.shape and weights.dtype==torch.float32 and weights.is_contiguous()
    assert q.shape==(m,768) and w1.shape==(512,4096,384) and w2.shape==(512,768,2048)
    tile,(t1,c1,_),(t2,c2,_),(k1,k2),dynamic=tactic or plan(m)
    e,l,inv,perm,count=routes(ids,weights,tile,meta)
    opts=dict(tile_idx_to_expert_idx=e,tile_idx_to_mn_limit=l,num_non_exiting_tiles=count,
              a_dtype='float8_e4m3fn',b_dtype='float4_e2m1fn',sf_dtype='float8_e8m0fnu',
              sf_vec_size=32,enable_pdl=True,use_dynamic_scheduler=dynamic)
    x,xs=launch_gather_gemm(q,w1,s,s1,a1,token_id_mapping=perm,topk=10,
            c_dtype='float8_e4m3fn',quantize_output=True,mma_tiler_mn=t1,cluster_shape_mn=c1,
            activation_type=ActivationType.ClampedRelu2.value,clamped_relu2_limit=wrapper.clamped_relu2_limit,
            gated=False,k_steps=k1,sm_count=sms[0],**opts)
    y=launch_finalize_gemm(x,w2,xs,s2,a2,permuted_idx_to_expanded_idx=perm,token_final_scales=weights,
            mma_tiler_mn=t2,cluster_shape_mn=c2,use_fused_finalize=False,k_steps=k2,sm_count=sms[1],**opts)
    if not reduce:
        return y,inv,weights
    out=torch.empty((m,768),dtype=torch.bfloat16,device=q.device)
    moe_unpermute(y,out,inv,weights,m,10,enable_pdl=True,input_is_expanded=False,expected_active_slots=10)
    return out
