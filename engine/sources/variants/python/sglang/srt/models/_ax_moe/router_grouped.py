# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
import ctypes as C
import functools
import pathlib
import subprocess
import torch

_here = pathlib.Path(__file__).resolve().parent
class Args(C.Structure):
    _fields_ = [(i, C.c_void_p) for i in 'x gate latent bias tmp weights ids q s'.split()] + [('scale', C.c_float), ('m', C.c_int),('meta',C.c_void_p)]

@functools.lru_cache(None)
def load():
    from . import build
    fn=build.load().router4
    fn.argtypes=(Args,C.c_void_p,C.c_int)
    fn.restype=C.c_int
    return fn


def router(x,gate,latent,bias,scale,*,tmp=None,mode=0):
    m=x.shape[0]
    assert 1<=m<=16 and x.shape==(m,3072) and gate.shape==(512,3072) and latent.shape==(768,3072)
    assert x.dtype==gate.dtype==latent.dtype==torch.bfloat16 and bias.dtype==torch.float32 and bias.numel()==512
    assert all(t.is_contiguous() and t.device==x.device and t.data_ptr()%32==0 for t in (x,gate,latent,bias))
    if tmp is None:tmp=x.new_empty((m,4,1280),dtype=torch.float32)
    weights=x.new_empty((m,10),dtype=torch.float32)
    ids=x.new_empty((m,10),dtype=torch.int32)
    q=x.new_empty((m,768),dtype=torch.float8_e4m3fn)
    s=x.new_empty((m,24),dtype=torch.uint8)
    meta=x.new_empty(764,dtype=torch.int32) if 2<=m<=4 else None
    a=Args(*(t.data_ptr() for t in (x,gate,latent,bias,tmp,weights,ids,q,s)),scale,m,meta.data_ptr() if meta is not None else None)
    r=load()(a,torch.cuda.current_stream().cuda_stream,mode)
    if r:raise RuntimeError(f'router4 CUDA launch failed: {r}')
    return ids,weights,q,s,meta
