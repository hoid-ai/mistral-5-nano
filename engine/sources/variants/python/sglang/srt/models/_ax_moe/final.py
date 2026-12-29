# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""BF16 MoE finalization for up to 16 rows, SM100. Prepack projection once."""
import ctypes as C
import functools
import hashlib
from pathlib import Path
import subprocess
import tempfile
import torch

@functools.cache
def load():
    from . import build
    f=build.load().launch
    f.argtypes=[C.c_void_p]*7+[C.c_int,C.c_float,C.c_void_p]
    f.restype=C.c_int
    return f

def pack(up):
    assert up.shape==(3072,768) and up.dtype==torch.bfloat16
    return up.reshape(384,8,24,4,4,2).permute(0,2,1,4,3,5).contiguous().view(384,24,32,8)

def split(scratch,x,wts,norm,up,eps,mapping=None):
    if up.ndim==2: up=pack(up)
    m=x.shape[0] if wts is None else wts.shape[0]
    assert 1<=m<=16 and x.is_cuda and norm.numel()==768 and up.shape==(384,24,32,8)
    assert all(t.is_contiguous() and t.device==x.device and t.dtype==torch.bfloat16 and t.data_ptr()%16==0 for t in (x,norm,up,scratch) if t is not None)
    if scratch is not None: assert scratch.shape==(m,768)
    if wts is None: assert x.shape==(m,768) and mapping is None
    else:
        assert wts.shape==(m,10) and wts.is_contiguous() and wts.dtype==torch.float32 and wts.device==x.device
        assert x.numel()>=m*10*768 and x.shape[-1]==768
    if mapping is not None: assert mapping.is_contiguous() and mapping.numel()>=m*10 and mapping.dtype==torch.int32 and mapping.device==x.device
    y=torch.empty((m,3072),device=x.device,dtype=x.dtype)
    e=load()(*(None if t is None else t.data_ptr() for t in (x,wts,norm,up,y,scratch,mapping)),m,eps,torch.cuda.current_stream().cuda_stream)
    if e: raise RuntimeError(f'final launch: CUDA {e}')
    return y

def finish(x,wts,norm,up,eps,mapping=None):
    return split(None,x,wts,norm,up,eps,mapping)
