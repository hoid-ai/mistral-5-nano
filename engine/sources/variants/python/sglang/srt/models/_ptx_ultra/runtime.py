# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Combined V3 + SM103a PTX Ultrakernel Runtime for Mistral 5 Nano TP1 (B300).

Self-contained module installed into python/sglang/srt/models/_ptx_ultra/runtime.py.
Integrates verified 0-spill SM103a PTX kernels across all 4 target layer kinds:
  - 4 Dense FF layers (3072->12288->3072): ptx_mxfp8_mlp_v4 (M=1..64)
  - 12 GDP-alone layers: Track C mega_gdp_ptx (standalone=True, T in {2,3,4}, B>=1)
  - 20 GDP + MoE + shared FF layers: Track C mega_gdp_ptx (sv1_512_cs) + Track A
    ptx_router_64 + FlashInfer moe_swap_ab + ptx_final_64 + ptx_wide_quant +
    shared_ff (MXFP8 GEMM M<=16, ptx_mxfp8_mlp_v4 M=17..64), M=1..64
  - 12 Attention + MoE + shared FF layers: Track B1 b1_prescan_ptx + V3-I grouped
    DeepGEMM scan + paged top-k + Track B3 tr_b3mq (Triton split + PTX merge-quant)
    + Track A routed MoE (with Track B tuned SM caps) + ptx_wide_quant + shared_ff, M=1..64.

MTP draft model and draft graphs are intentionally left untouched.
"""
from __future__ import annotations

import ctypes as C
import functools
import os
from pathlib import Path
import subprocess
import torch

from flashinfer import block_scale_interleave
from flashinfer.fused_moe.cute_dsl.fused_moe import ActivationType, moe_sort
from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
    launch_gather_gemm,
    launch_finalize_gemm,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
    LOG2E,
    LOGE2,
    _choose_num_kv_splits,
    _sparse_mqa_fp8_split_kernel,
)
from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.layers.quantization.mxfp8_input import (
    accepts_mxfp8_swizzled_input,
    batch_invariant_or_deterministic,
)

_DIR = Path(__file__).resolve().parent


def _compile_and_load(name: str, std: str = "c++20", fast_math: bool = True) -> C.CDLL:
    so = _DIR / f"{name}.so"
    cu = _DIR / f"{name}.cu"
    if not so.exists():
        tmp = _DIR / f".{name}.{os.getpid()}.so"
        cmd = [
            "nvcc", "-O3", f"-std={std}",
            "-Xcompiler", "-fPIC", "-shared",
            "-gencode", "arch=compute_103a,code=sm_103a",
        ]
        if fast_math:
            cmd.append("--use_fast_math")
        cmd.extend([str(cu), "-o", str(tmp)])
        subprocess.check_call(cmd)
        os.replace(tmp, so)
    return C.CDLL(str(so))


class _RtArgs(C.Structure):
    _fields_ = [
        (n, C.c_void_p) for n in "x gate latent bias tmp weights ids q s".split()
    ] + [("scale", C.c_float), ("m", C.c_int), ("metadata", C.c_void_p)]


_LIBS: dict[str, C.CDLL] = {}


def _libs() -> dict[str, C.CDLL]:
    if not _LIBS:
        mlp = _compile_and_load("ptx_mxfp8_mlp_v4", std="c++20", fast_math=True)
        mlp.ptx_mxfp8_mlp_v4.argtypes = [C.c_void_p] * 10 + [
            C.c_int, C.c_int, C.c_float, C.c_int, C.c_void_p,
        ]
        mlp.ptx_mxfp8_mlp_v4.restype = C.c_int

        wq = _compile_and_load("ptx_wide_quant", std="c++20", fast_math=True)
        wq.ptx_wide_mxfp8_quant.argtypes = [C.c_void_p] * 8 + [
            C.c_int, C.c_int, C.c_int, C.c_float, C.c_int, C.c_void_p,
        ]
        wq.ptx_wide_mxfp8_quant.restype = C.c_int
        wq.ptx_act_mxfp8_quant.argtypes = [C.c_void_p] * 3 + [
            C.c_int, C.c_int, C.c_float, C.c_void_p,
        ]
        wq.ptx_act_mxfp8_quant.restype = C.c_int

        rt = _compile_and_load("ptx_router_64", std="c++20", fast_math=True)
        rt.ptx_router64.argtypes = (_RtArgs, C.c_void_p)
        rt.ptx_router64.restype = C.c_int

        fn = _compile_and_load("ptx_final_64", std="c++20", fast_math=True)
        fn.ptx_final64.argtypes = [C.c_void_p] * 7 + [
            C.c_int, C.c_float, C.c_int, C.c_void_p,
        ]
        fn.ptx_final64.restype = C.c_int

        b1 = _compile_and_load("b1_prescan_ptx", std="c++20", fast_math=False)
        b1.b1_dual_quant_and_kw.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_float, C.c_void_p,
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_void_p,
        ]
        b1.b1_dual_quant_and_kw.restype = C.c_int
        b1.b1_post_proj_store_and_qquant.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_float, C.c_float,
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p,
        ]
        b1.b1_post_proj_store_and_qquant.restype = C.c_int

        b3 = _compile_and_load("b3_sparse_mqa_ptx", std="c++17", fast_math=False)
        b3.b3_sparse_mqa_merge_quant.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_int, C.c_void_p,
        ]
        b3.b3_sparse_mqa_merge_quant.restype = C.c_int

        _LIBS.update(mlp=mlp, wq=wq, rt=rt, fn=fn, b1=b1, b3=b3)
    return _LIBS


class _StaticScratch:
    """Single pre-allocated CUDA-graph-safe static workspace for M=1..64."""

    def __init__(self, device: torch.device):
        # Track A MLP scratch (shared & dense)
        self.mlp_sh_xq = torch.empty((24, 64, 128), dtype=torch.uint8, device=device)
        self.mlp_sh_xs = torch.zeros((24, 512), dtype=torch.uint8, device=device)
        self.mlp_sh_hq = torch.empty((32, 64, 128), dtype=torch.uint8, device=device)
        self.mlp_sh_hs = torch.zeros((32, 512), dtype=torch.uint8, device=device)

        self.mlp_dn_xq = torch.empty((24, 64, 128), dtype=torch.uint8, device=device)
        self.mlp_dn_xs = torch.zeros((24, 512), dtype=torch.uint8, device=device)
        self.mlp_dn_hq = torch.empty((96, 64, 128), dtype=torch.uint8, device=device)
        self.mlp_dn_hs = torch.zeros((96, 512), dtype=torch.uint8, device=device)

        # Track A router & final scratch
        self.rt_tmp = torch.empty((64, 4, 1280), dtype=torch.float32, device=device)
        self.rt_meta = torch.empty(3044, dtype=torch.int32, device=device)
        self.fn_scratch = torch.empty((64, 768), dtype=torch.bfloat16, device=device)

        # Track A wide-quant scratch (row-major Q + 128x4 swizzled S, covers M=1..64)
        self.wq_q = torch.empty((64, 3072), dtype=torch.float8_e4m3fn, device=device)
        self.wq_s = torch.zeros(3072 * 4, dtype=torch.uint8, device=device)
        self.wq_aq = torch.empty((64, 4096), dtype=torch.float8_e4m3fn, device=device)
        self.wq_as = torch.zeros(4096 * 4, dtype=torch.uint8, device=device)

        # Track B1 scratch (index_q & index_w pre-zeroed; B1 writes heads 0..3 only!)
        self.b1_q_x = torch.empty((64, 3072), dtype=torch.float8_e4m3fn, device=device)
        self.b1_s_x = torch.zeros(128 * 96, dtype=torch.uint8, device=device)
        self.b1_q_norm = torch.empty((64, 3072), dtype=torch.float8_e4m3fn, device=device)
        self.b1_s_norm = torch.zeros(128 * 96, dtype=torch.uint8, device=device)
        self.b1_kw_out = torch.empty((64, 132), dtype=torch.bfloat16, device=device)
        self.b1_index_q = torch.zeros((64, 32, 128), dtype=torch.float8_e4m3fn, device=device)
        self.b1_index_w = torch.zeros((64, 32), dtype=torch.float32, device=device)

        # Track B3 scratch: M * ns <= 512 for all M=1..64 with ns <= 64
        self.b3_mid_out = torch.empty((1024, 16, 256), dtype=torch.float32, device=device)
        self.b3_mid_lse = torch.empty((1024, 16), dtype=torch.float32, device=device)
        self.b3_mid_max = torch.empty((1024, 16), dtype=torch.float32, device=device)
        self.b3_o_q = torch.empty((64, 4096), dtype=torch.float8_e4m3fn, device=device)
        self.b3_o_s = torch.zeros(128 * 128, dtype=torch.uint8, device=device)


_SCRATCH: dict[int, _StaticScratch] = {}
_ALT_HIPRIO: dict[int, torch.cuda.Stream] = {}


def _get_scratch(device: torch.device) -> _StaticScratch:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sc = _SCRATCH.get(idx)
    if sc is None:
        sc = _StaticScratch(device)
        _SCRATCH[idx] = sc
    return sc


def _get_hiprio_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _ALT_HIPRIO.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device, priority=-1)
        _ALT_HIPRIO[idx] = s
    return s


@functools.lru_cache(None)
def _static_m1_routes(device: torch.device, tile: int):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm singleton FI metadata before capture")
    i = torch.arange(10, device=device, dtype=torch.int32)
    inv = (i * tile).view(1, 10)
    perm = torch.zeros(10 * tile, device=device, dtype=torch.int32)
    perm[::tile] = i
    res = (inv.flatten() + 1, inv, perm, torch.tensor([10], device=device, dtype=torch.int32))
    torch.cuda.current_stream(device).synchronize()
    return res


def _pack_fc2_up(up: torch.Tensor) -> torch.Tensor:
    """Exact BF16 up-projection permutation matching _ax_moe/final.py:pack & ptx_final_64.cu."""
    assert up.shape == (3072, 768) and up.dtype == torch.bfloat16
    return up.reshape(384, 8, 24, 4, 4, 2).permute(0, 2, 1, 4, 3, 5).contiguous().view(384, 24, 32, 8)


def _pack_mxfp8_w(w_fp8: torch.Tensor, w_sf_swz: torch.Tensor):
    n, k = w_fp8.shape
    j = torch.arange(8, device=w_fp8.device)
    idx = (j[None, :] ^ j[:, None]).repeat(16, 1).view(1, 1, 128, 8, 1)
    v = w_fp8.view(torch.uint8).view(n // 128, 128, k // 128, 8, 16).transpose(1, 2)
    return v.gather(3, idx.expand_as(v)).contiguous(), w_sf_swz.contiguous()


def _get_swizzled_scale(proj) -> torch.Tensor:
    sw = getattr(proj, "weight_scale_inv_swizzled", None)
    if sw is not None:
        return sw.contiguous()
    return block_scale_interleave(proj.weight_scale_inv.contiguous()).contiguous()


def _prepare_mlp(mlp) -> None:
    if hasattr(mlp, "_ptx_up"):
        return
    if not (
        hasattr(mlp, "up_proj")
        and hasattr(mlp, "down_proj")
        and hasattr(mlp.up_proj, "weight")
        and mlp.up_proj.weight.dtype == torch.float8_e4m3fn
        and mlp.down_proj.weight.dtype == torch.float8_e4m3fn
        and mlp.up_proj.weight.shape[1] == 3072
        and mlp.up_proj.weight.shape[0] in (4096, 12288)
        and mlp.down_proj.weight.shape == (3072, mlp.up_proj.weight.shape[0])
    ):
        return
    mlp._ptx_up = _pack_mxfp8_w(mlp.up_proj.weight, _get_swizzled_scale(mlp.up_proj))
    mlp._ptx_dn = _pack_mxfp8_w(mlp.down_proj.weight, _get_swizzled_scale(mlp.down_proj))
    mlp._ptx_inter = int(mlp.up_proj.weight.shape[0])
    mlp._ptx_clamp = float(mlp.clamp_value)


@torch.no_grad()
def prepare_model(text_model) -> None:
    """Compile all SM103a PTX libraries, pre-pack weights, and allocate static scratch before capture."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return
    _libs()
    from sglang.srt.layers.attention.linear import mega_gdp
    mega_gdp.library()

    device = None
    n_moe = 0
    n_dense = 0
    for layer in getattr(text_model, "layers", ()):
        if hasattr(layer, "moe"):
            moe = layer.moe
            if (
                hasattr(moe, "fc2_latent_proj")
                and moe.fc2_latent_proj.weight.shape == (3072, 768)
                and moe.fc2_latent_proj.weight.dtype == torch.bfloat16
            ):
                if not hasattr(moe, "_up4"):
                    moe._up4 = _pack_fc2_up(moe.fc2_latent_proj.weight)
                device = moe.fc2_latent_proj.weight.device
                n_moe += 1
            if hasattr(moe, "shared_experts"):
                _prepare_mlp(moe.shared_experts)
        elif getattr(layer, "is_mlp", False) and hasattr(layer, "mlp"):
            _prepare_mlp(layer.mlp)
            if hasattr(layer.mlp, "_ptx_up"):
                device = layer.mlp.up_proj.weight.device
                n_dense += 1

    if device is not None and device.type == "cuda":
        _get_scratch(device)
        _get_hiprio_stream(device)
        _static_m1_routes(device, 16)
        torch.cuda.current_stream(device).synchronize()
        print(f"PTX_ULTRA prepared: moe={n_moe} dense_ff={n_dense} device={device}", flush=True)


_SEEN_DENSE = set()
_SEEN_ATTN = set()
_SEEN_WIDE = set()


def dense_ff_forward(mlp, x: torch.Tensor, forward_batch, skip_all_reduce: bool = False) -> torch.Tensor:
    """SM103a tcgen05 MXFP8 Dense FF (3072->12288->3072, M=1..64)."""
    mode = forward_batch.forward_mode
    m = x.shape[0]
    if not (
        not skip_all_reduce
        and (mode.is_decode() or mode.is_target_verify())
        and 1 <= m <= 64
        and x.ndim == 2
        and x.shape[1] == 3072
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and hasattr(mlp, "_ptx_up")
        and mlp._ptx_inter == 12288
        and not batch_invariant_or_deterministic()
    ):
        return mlp(x, skip_all_reduce=skip_all_reduce)

    sc = _get_scratch(x.device)
    y = torch.empty((m, 3072), dtype=torch.bfloat16, device=x.device)
    (wu, swu), (wd, swd) = mlp._ptx_up, mlp._ptx_dn
    cid = 2 if m <= 8 else 1
    if m not in _SEEN_DENSE:
        _SEEN_DENSE.add(m)
        print(f"PTX_ULTRA dense_ff M={m} cid={cid}", flush=True)
    r = _libs()["mlp"].ptx_mxfp8_mlp_v4(
        x.data_ptr(), wu.data_ptr(), swu.data_ptr(),
        wd.data_ptr(), swd.data_ptr(),
        sc.mlp_dn_xq.data_ptr(), sc.mlp_dn_xs.data_ptr(),
        sc.mlp_dn_hq.data_ptr(), sc.mlp_dn_hs.data_ptr(),
        y.data_ptr(), m, 12288, C.c_float(mlp._ptx_clamp),
        cid, torch.cuda.current_stream().cuda_stream,
    )
    if r != 0:
        raise RuntimeError(f"ptx_mxfp8_mlp_v4(dense) failed: {r}")
    return y


def attention_forward(
    attn_mod,
    hidden_states: torch.Tensor,
    forward_batch,
    *,
    skip_all_reduce: bool = False,
    output_rows=None,
):
    """Track B1 (dual MXFP8 quant + kw + store/qquant) + V3-I grouped scan + Track B3 tr_b3mq."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    M = hidden_states.shape[0]
    backend = get_attn_backend()
    if backend is None:
        return None
    if hasattr(backend, "full_attn_backend"):
        backend = backend.full_attn_backend
    elif hasattr(backend, "attn_backend"):
        backend = backend.attn_backend
    if not hasattr(backend, "_topk_slots") or getattr(backend, "_lex_draft", False):
        return None

    idx = attn_mod.indexer
    layer = attn_mod.attn
    decode = backend._decode
    mode = forward_batch.forward_mode
    eligible = (
        idx is not None
        and decode is not None
        and (mode.is_decode() or mode.is_target_verify())
        and decode.rows.requests.numel() == M
        and 1 <= M <= 64
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == 3072
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and output_rows is None
        and not batch_invariant_or_deterministic()
        and not getattr(backend, "deterministic", False)
        and backend.index_topk == 2048
        and layer.tp_q_head_num == 16
        and attn_mod.q_size == 4096
        and idx.padded_heads == 32
        and accepts_mxfp8_swizzled_input(attn_mod.qkv_proj)
        and accepts_mxfp8_swizzled_input(idx.wq_b)
        and accepts_mxfp8_swizzled_input(attn_mod.o_proj)
        and backend.token_to_kv_pool.is_fp8
    )
    if not eligible:
        return None

    sc = _get_scratch(hidden_states.device)
    libs = _libs()
    st = torch.cuda.current_stream().cuda_stream
    pool = backend.token_to_kv_pool
    kv_rows = pool.get_kv_rows(layer.layer_id)
    index_k_pages = pool.get_index_k_with_scale_buffer(layer.layer_id)

    q_x = sc.b1_q_x[:M]
    q_norm = sc.b1_q_norm[:M]
    kw_out = sc.b1_kw_out[:M]
    index_q = sc.b1_index_q[:M]
    index_w = sc.b1_index_w[:M]

    # 1. B1-A: Fused dual MXFP8 quant + wk_weights [M, 132] BF16 GEMM
    ln = idx.q_input_norm
    err = libs["b1"].b1_dual_quant_and_kw(
        hidden_states.data_ptr(),
        ln.weight.data_ptr(),
        ln.bias.data_ptr(),
        float(ln.variance_epsilon),
        idx.wk_weights.weight.data_ptr(),
        q_x.data_ptr(),
        sc.b1_s_x.data_ptr(),
        q_norm.data_ptr(),
        sc.b1_s_norm.data_ptr(),
        kw_out.data_ptr(),
        M,
        st,
    )
    if err != 0:
        raise RuntimeError(f"b1_dual_quant_and_kw err={err}")

    # 2. Pre-quantized MXFP8 GEMMs
    qkv, _ = attn_mod.qkv_proj(Mxfp8SwizzledInput(q_x, sc.b1_s_x))
    q_idx, _ = idx.wq_b(Mxfp8SwizzledInput(q_norm, sc.b1_s_norm))

    # 3. B1-C: Fused KV store + index_k norm/quant/store + query quant (4 active heads)
    loc = forward_batch.out_cache_loc
    kn = idx.k_norm
    st = torch.cuda.current_stream().cuda_stream
    err = libs["b1"].b1_post_proj_store_and_qquant(
        qkv.data_ptr(),
        q_idx.data_ptr(),
        kw_out.data_ptr(),
        loc.data_ptr(),
        kn.weight.data_ptr(),
        kn.bias.data_ptr(),
        float(kn.eps),
        float(idx.weights_scale),
        kv_rows.data_ptr(),
        index_k_pages.data_ptr(),
        index_q.data_ptr(),
        index_w.data_ptr(),
        M,
        qkv.stride(0),
        idx.padded_heads,
        1 if loc.dtype == torch.int64 else 0,
        1 if kn.weight.dtype == torch.float32 else 0,
        st,
    )
    if err != 0:
        raise RuntimeError(f"b1_post_proj_store_and_qquant err={err}")
    q = qkv[:, : attn_mod.q_size].reshape(M, layer.tp_q_head_num, 256)

    # 4. V3-I grouped DeepGEMM index scan + paged top-k
    slots = backend._topk_slots(
        layer, forward_batch, decode.rows, None,
        index_q=index_q, index_weights=index_w, decode=decode,
    )
    topk_lens = decode.topk_lens

    # 5. Sparse MQA Attention:
    #    - M <= 8: B3 tr_b3mq (Triton split-KV + PTX fused merge & MXFP8 swizzled quant -> o_proj)
    #    - M >  8: FlashMLA Tensor-Core backend._attend -> o_proj (keeps B1 pre-scan + V3-I grouped scan!)
    if M <= 8:
        max_ns = 64 if M <= 4 else 32
        ns = min(int(_choose_num_kv_splits(M, 1, 2048, 148)), max_ns)
        if M * ns > 1024:
            ns = 1024 // M
        if (M, ns) not in _SEEN_ATTN:
            _SEEN_ATTN.add((M, ns))
            print(f"PTX_ULTRA attn_b1_b3 M={M} ns={ns} scan_w={decode.scan_width}", flush=True)

        mo = sc.b3_mid_out[: M * ns].view(M, 16, ns, 256)
        ml = sc.b3_mid_lse[: M * ns].view(M, 16, ns)
        mm = sc.b3_mid_max[: M * ns].view(M, 16, ns)
        split_n = 32 if backend.index_topk <= 32 * ns else 64
        kv_3d = kv_rows.view(-1, 1, 528)
        idx_3d = slots.unsqueeze(1)
        _sparse_mqa_fp8_split_kernel[(M, 1, ns)](
            q,
            kv_3d.view(torch.float8_e4m3fn),
            kv_3d,
            idx_3d,
            topk_lens,
            mo,
            ml,
            mm,
            kv_3d.shape[0],
            16,
            backend.index_topk,
            q.stride(0),
            q.stride(1),
            kv_3d.stride(0),
            idx_3d.stride(0),
            mo.stride(0),
            mo.stride(1),
            mo.stride(2),
            ml.stride(0),
            ml.stride(1),
            ml.stride(2),
            layer.scaling * LOG2E,
            NUM_KV_SPLITS=ns,
            BLOCK_H=16,
            BLOCK_N=split_n,
            GROUP_SIZE=128,
            HAS_TOPK_LENGTH=True,
            LOGE2_VAL=LOGE2,
            num_warps=4,
            num_stages=2,
        )
        o_q = sc.b3_o_q[:M]
        err = libs["b3"].b3_sparse_mqa_merge_quant(
            mo.data_ptr(),
            ml.data_ptr(),
            0,
            o_q.data_ptr(),
            sc.b3_o_s.data_ptr(),
            M,
            ns,
            torch.cuda.current_stream().cuda_stream,
        )
        if err != 0:
            raise RuntimeError(f"b3_sparse_mqa_merge_quant err={err}")
        out, _ = attn_mod.o_proj(
            Mxfp8SwizzledInput(o_q, sc.b3_o_s), skip_all_reduce=skip_all_reduce
        )
        return out
    else:
        if (M, 0) not in _SEEN_ATTN:
            _SEEN_ATTN.add((M, 0))
            print(f"PTX_ULTRA attn_b1_flashmla M={M} scan_w={decode.scan_width}", flush=True)
        out_buf = getattr(forward_batch, "_attn_output", None)
        out_buf = out_buf.view_as(q) if out_buf is not None else q.new_empty(q.shape)
        backend._attend(
            q if backend.kernels == "triton" else q.contiguous(),
            kv_rows,
            slots.unsqueeze(1),
            layer.scaling,
            None,
            topk_lens,
            out_buf,
        )
        out, _ = attn_mod.o_proj(out_buf.view(M, -1), skip_all_reduce=skip_all_reduce)
        return out


def _wide_and_shared_ptx(layer, streams, partial, *, use_smx_gemm: bool, cid: int = 0) -> torch.Tensor:
    m = partial.shape[0]
    mlp = layer.moe.shared_experts
    conn = layer.mixer_residual_connection
    read = layer.moe_residual_connection.read_weight
    norm = layer.pre_moe_layernorm
    sc = _get_scratch(partial.device)
    libs = _libs()
    st = torch.cuda.current_stream().cuda_stream

    if use_smx_gemm:
        q = sc.wq_q[:m]
        r = libs["wq"].ptx_wide_mxfp8_quant(
            streams.data_ptr(), partial.data_ptr(),
            conn.write_scale.data_ptr(), conn.retention.data_ptr(), read.data_ptr(),
            norm.weight.data_ptr(), q.data_ptr(), sc.wq_s.data_ptr(),
            m, streams.stride(0), partial.stride(0),
            C.c_float(norm.variance_epsilon), 0, st,
        )
        if r != 0:
            raise RuntimeError(f"ptx_wide_mxfp8_quant(0) failed: {r}")
        h, _ = mlp.up_proj(Mxfp8SwizzledInput(q, sc.wq_s))
        aq = sc.wq_aq[:m]
        st = torch.cuda.current_stream().cuda_stream
        r = libs["wq"].ptx_act_mxfp8_quant(
            h.data_ptr(), aq.data_ptr(), sc.wq_as.data_ptr(),
            m, 4096, C.c_float(mlp._ptx_clamp), st,
        )
        if r != 0:
            raise RuntimeError(f"ptx_act_mxfp8_quant failed: {r}")
        return mlp.down_proj(Mxfp8SwizzledInput(aq, sc.wq_as), skip_all_reduce=False)[0]
    else:
        r = libs["wq"].ptx_wide_mxfp8_quant(
            streams.data_ptr(), partial.data_ptr(),
            conn.write_scale.data_ptr(), conn.retention.data_ptr(), read.data_ptr(),
            norm.weight.data_ptr(), sc.mlp_sh_xq.data_ptr(), sc.mlp_sh_xs.data_ptr(),
            m, streams.stride(0), partial.stride(0),
            C.c_float(norm.variance_epsilon), 1, st,
        )
        if r != 0:
            raise RuntimeError(f"ptx_wide_mxfp8_quant(1) failed: {r}")
        y = torch.empty((m, 3072), dtype=torch.bfloat16, device=partial.device)
        (wu, swu), (wd, swd) = mlp._ptx_up, mlp._ptx_dn
        r = libs["mlp"].ptx_mxfp8_mlp_v4(
            0, wu.data_ptr(), swu.data_ptr(),
            wd.data_ptr(), swd.data_ptr(),
            sc.mlp_sh_xq.data_ptr(), sc.mlp_sh_xs.data_ptr(),
            sc.mlp_sh_hq.data_ptr(), sc.mlp_sh_hs.data_ptr(),
            y.data_ptr(), m, 4096, C.c_float(mlp._ptx_clamp),
            cid, st,
        )
        if r != 0:
            raise RuntimeError(f"ptx_mxfp8_mlp_v4(shared) failed: {r}")
        return y


def _run_routed(moe, x: torch.Tensor, *, sms, tactic) -> torch.Tensor:
    e_mod = moe.experts
    w_wrap = e_mod._cutedsl_wrapper
    m = x.shape[0]
    sc = _get_scratch(x.device)
    libs = _libs()

    w = torch.empty((m, 10), dtype=torch.float32, device=x.device)
    ids = torch.empty((m, 10), dtype=torch.int32, device=x.device)
    q = torch.empty((m, 768), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, 24), dtype=torch.uint8, device=x.device)
    use_meta = 2 <= m <= 8
    rt_args = _RtArgs(
        *(t.data_ptr() for t in (
            x, moe.gate.weight, moe.fc1_latent_proj.weight,
            moe.gate.e_score_correction_bias, sc.rt_tmp, w, ids, q, s,
        )),
        float(moe.routed_scaling_factor),
        m,
        sc.rt_meta.data_ptr() if use_meta else 0,
    )
    st = torch.cuda.current_stream().cuda_stream
    r = libs["rt"].ptx_router64(rt_args, st)
    if r != 0:
        raise RuntimeError(f"ptx_router64 failed: {r}")

    if m == 1:
        l, inv, perm, count = _static_m1_routes(x.device, 16)
        e = ids.view(-1)
    elif use_meta:
        meta = sc.rt_meta
        e = meta[: 10 * m]
        l = meta[160 : 160 + 10 * m]
        inv = meta[320 : 320 + 10 * m].view(m, 10)
        perm = meta[480 : 480 + 160 * m]
        count = meta[3040:3041]
    else:
        e, l, inv, perm, _, count = moe_sort(ids, w, 512, 10, tile_tokens_dim=16, enable_pdl=True)

    a1, _, a2 = e_mod._cutedsl_scales
    a, b, k1, k2 = tactic
    t1 = (a, 16)
    c1 = (2 if a >= 256 else 1, 1)
    t2 = (b, 16)
    c2 = (2 if b >= 256 else 1, 1)
    opts = dict(
        tile_idx_to_expert_idx=e,
        tile_idx_to_mn_limit=l,
        num_non_exiting_tiles=count,
        a_dtype="float8_e4m3fn",
        b_dtype="float4_e2m1fn",
        sf_dtype="float8_e8m0fnu",
        sf_vec_size=32,
        enable_pdl=True,
        use_dynamic_scheduler=False,
    )
    hx, hxs = launch_gather_gemm(
        q, e_mod.w13_weight, s, e_mod.w13_weight_scale, a1,
        token_id_mapping=perm, topk=10, c_dtype="float8_e4m3fn", quantize_output=True,
        mma_tiler_mn=t1, cluster_shape_mn=c1,
        activation_type=ActivationType.ClampedRelu2.value,
        clamped_relu2_limit=w_wrap.clamped_relu2_limit,
        gated=False, k_steps=k1, sm_count=sms[0], **opts,
    )
    y = launch_finalize_gemm(
        hx, e_mod.w2_weight, hxs, e_mod.w2_weight_scale, a2,
        permuted_idx_to_expanded_idx=perm, token_final_scales=w,
        mma_tiler_mn=t2, cluster_shape_mn=c2, use_fused_finalize=False,
        k_steps=k2, sm_count=sms[1], **opts,
    )

    out = torch.empty((m, 3072), dtype=torch.bfloat16, device=x.device)
    force_split = 1 if m >= 16 else 0
    r = libs["fn"].ptx_final64(
        y.data_ptr(), w.data_ptr(), moe.fc2_norm.weight.data_ptr(), moe._up4.data_ptr(),
        out.data_ptr(), sc.fn_scratch.data_ptr() if force_split else 0,
        inv.data_ptr(), m, C.c_float(moe.fc2_norm.variance_epsilon), force_split,
        torch.cuda.current_stream().cuda_stream,
    )
    if r != 0:
        raise RuntimeError(f"ptx_final64 failed: {r}")
    return out


def wide_eligible(layer, first: torch.Tensor, routed, forward_batch) -> bool:
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return False
    m = first.shape[0]
    if not (1 <= m <= 64 and first.ndim == 2 and first.shape[1] == 3072):
        return False
    if first.dtype != torch.bfloat16 or not first.is_cuda or not first.is_contiguous():
        return False
    if routed is not None and (
        routed.shape != first.shape or routed.dtype != torch.bfloat16 or not routed.is_contiguous()
    ):
        return False
    moe = layer.moe
    if moe.reduce_routed or moe.gather_tokens or moe.tiny_gate_max_tokens <= 0:
        return False
    if batch_invariant_or_deterministic():
        return False
    if not (hasattr(moe, "_up4") and hasattr(moe.shared_experts, "_ptx_up")):
        return False
    mlp = moe.shared_experts
    if not (
        mlp._ptx_inter == 4096
        and accepts_mxfp8_swizzled_input(mlp.up_proj)
        and accepts_mxfp8_swizzled_input(mlp.down_proj)
    ):
        return False
    e = moe.experts
    if not hasattr(e, "_cutedsl_wrapper"):
        return False
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import ensure_cutedsl_wrapper
    ensure_cutedsl_wrapper(e, quant_mode="w4a8")
    w = e._cutedsl_wrapper
    return bool(
        w.quant_mode == "w4a8"
        and w.swap_ab
        and w.enable_pdl
        and w.clamped_relu2_limit is not None
        and w.top_k == 10
        and w.num_experts == 512
        and w.num_local_experts == 512
        and w.intermediate_size == 4096
        and w.hidden_size == 768
        and w.output_dtype == torch.bfloat16
        and moe.fc2_latent_proj.weight.dtype == torch.bfloat16
        and moe.fc1_latent_proj.weight.dtype == torch.bfloat16
    )


def forward_wide(layer, streams, first, routed, forward_batch, alt):
    """Unified PTX joint forward_wide for both GDP+MoE (20L) and Attention+MoE (12L), M=1..64."""
    m = first.shape[0]
    x = routed if routed is not None else first
    main = torch.cuda.current_stream()
    uses_gdp = layer.uses_gdp

    if uses_gdp:
        if m == 1:
            sms, tactic, hiprio, bmode, use_smx = (112, 84), (128, 128, 8, 8), False, False, True
        elif m <= 4:
            sms, tactic, hiprio, bmode, use_smx = (112, 84), (128, 128, 8, 4), False, False, True
        elif m <= 8:
            sms, tactic, hiprio, bmode, use_smx = (132, 116), (128, 128, 8, 4), False, True, True
        elif m <= 16:
            sms, tactic, hiprio, bmode, use_smx = (136, 128), (512, 256, 4, 4), True, False, True
        else:
            sms, tactic, hiprio, bmode, use_smx = (128, 112), (512, 256, 4, 4), True, False, False
    else:
        if m == 1:
            sms, tactic, hiprio, bmode, use_smx = (112, 84), (128, 128, 8, 8), False, False, True
        elif m <= 4:
            sms, tactic, hiprio, bmode, use_smx = (112, 84), (128, 128, 8, 4), False, False, True
        elif m <= 8:
            sms, tactic, hiprio, bmode, use_smx = (112, 84), (512, 256, 8, 8), False, False, True
        elif m <= 16:
            sms, tactic, hiprio, bmode, use_smx = (120, 100), (512, 256, 4, 4), False, False, True
        else:
            sms, tactic, hiprio, bmode, use_smx = (128, 112), (512, 256, 4, 4), False, False, False

    key = (m, uses_gdp)
    if key not in _SEEN_WIDE:
        _SEEN_WIDE.add(key)
        print(
            f"PTX_ULTRA wide M={m} gdp={uses_gdp} sms={sms} tactic={tactic} "
            f"hiprio={hiprio} bmode={bmode} smx={use_smx}",
            flush=True,
        )

    alt_s = _get_hiprio_stream(first.device) if hiprio else alt
    x.record_stream(alt_s)
    alt_s.wait_stream(main)

    def _run_mixer():
        if uses_gdp:
            from sglang.srt.layers.attention.linear.mega_gdp import try_verify
            gdp_var = "sv1_512" if m <= 8 else "sv1_512_cs"
            p = try_verify(layer.mixer, first, forward_batch, standalone=False, variant=gdp_var)
            if p is not None:
                return p
            return layer.mixer(first, forward_batch, skip_all_reduce=False)
        return layer.self_attn(first, forward_batch, skip_all_reduce=False)

    if bmode:
        partial = _run_mixer()
        with torch.cuda.stream(alt_s):
            extra = _run_routed(layer.moe, x, sms=sms, tactic=tactic)
        update = _wide_and_shared_ptx(layer, streams, partial, use_smx_gemm=use_smx, cid=0)
    else:
        with torch.cuda.stream(alt_s):
            extra = _run_routed(layer.moe, x, sms=sms, tactic=tactic)
        partial = _run_mixer()
        update = _wide_and_shared_ptx(layer, streams, partial, use_smx_gemm=use_smx, cid=0)

    main.wait_stream(alt_s)
    extra.record_stream(main)
    return update, extra
