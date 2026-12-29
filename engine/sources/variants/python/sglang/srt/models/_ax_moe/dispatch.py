# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Low-row TP1 Mistral 5 routed and shared branch for SM103.

The expert matrix multiplications use the installed FlashInfer 0.7.8. No
weight format conversion except a BF16 permutation of the up-projection.
The deployment loads immutable weights before graph capture.
"""
import torch
from . import fiopt, final, router_grouped, sharedmx
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic


# (physical rows, GDP mixer) -> (SM caps, channel tile widths, K steps).
_PLANS = {(8, True): (128, 112, 128, 128, 8, 4), (8, False): (112, 84, 512, 256, 8, 8), (16, True): (120, 100, 512, 256, 4, 4), (16, False): (120, 100, 512, 256, 4, 4)}
_seen = set()


def enabled(moe, x, fb, uses_gdp):
    mode=fb.forward_mode
    return ((mode.is_decode() or mode.is_target_verify())
            and (0<x.shape[0]<=4 or (mode.is_target_verify()
                 and fb.spec_info.draft_token_num==4 and (x.shape[0],uses_gdp) in _PLANS)) and x.shape[-1]==3072
            and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and not (moe.reduce_routed or moe.gather_tokens or batch_invariant_or_deterministic())
            and moe.tiny_gate_max_tokens>0
            and torch.cuda.get_device_capability(x.device)==(10,3))


def route(moe, x, uses_gdp):
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import ensure_cutedsl_wrapper
    e=moe.experts
    if not hasattr(e,'_cutedsl_wrapper'):
        return moe.routed_local(x)
    ensure_cutedsl_wrapper(e, quant_mode='w4a8')
    w=e._cutedsl_wrapper
    if not (w.quant_mode=='w4a8' and w.swap_ab and w.enable_pdl and w.clamped_relu2_limit is not None
            and w.top_k==10 and w.num_experts==512 and w.num_local_experts==512
            and w.intermediate_size==4096 and w.hidden_size==768 and w.output_dtype==torch.bfloat16
            and moe.fc2_latent_proj.weight.dtype==torch.bfloat16
            and moe.fc1_latent_proj.weight.dtype==torch.bfloat16):
        return moe.routed_local(x)
    if not hasattr(moe,'_ax_perm'):
        if torch.cuda.is_current_stream_capturing():
            return moe.routed_local(x)
        moe._ax_perm=final.pack(moe.fc2_latent_proj.weight)
    ids,weights,q,s,meta=router_grouped.router(x,moe.gate.weight,moe.fc1_latent_proj.weight,
                     moe.gate.e_score_correction_bias,moe.routed_scaling_factor)
    e0,_,b=e._cutedsl_scales
    sms=(112,84)
    tactic=None
    if len(x)>4:
        key=(len(x),uses_gdp)
        u,v,a,c,k1,k2=_PLANS[key]
        sms=(u,v)
        def stage(n):return ((n,16),(2 if n>=256 else 1,1),False)
        tactic=(16,stage(a),stage(c),(k1,k2),False)
        if key not in _seen:
            _seen.add(key)
            print('AX_WIDE',key,_PLANS[key],flush=True)
    z,mp,wt=fiopt.run(w,q,s,ids,weights,e.w13_weight,e.w13_weight_scale,e0,None,
                      e.w2_weight,e.w2_weight_scale,b,meta=meta,reduce=False,sms=sms,tactic=tactic)
    return final.finish(z,wt,moe.fc2_norm.weight,moe._ax_perm,moe.fc2_norm.variance_epsilon,mp)


def shared(moe,x,fb,skip_all_reduce=False,uses_gdp=False):
    mlp=moe.shared_experts
    if enabled(moe,x,fb,uses_gdp) and sharedmx.eligible(mlp,x):
        return sharedmx.shared_forward(mlp,x,skip_all_reduce)
    return mlp(x,skip_all_reduce=skip_all_reduce)
