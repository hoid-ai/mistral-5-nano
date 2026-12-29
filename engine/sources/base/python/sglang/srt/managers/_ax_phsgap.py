# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
# and https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py

"""Pack Householder-major GDP inputs for the FlashInfer and FLA kernels."""

import torch
import triton
import triton.language as tl

import types, functools


@triton.jit
def _prefill_gates(A,B,Upper,Log,Dt,Decay,Beta,stride_a,stride_b,H:tl.constexpr,N:tl.constexpr,GATES:tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, GATES)
    a = tl.load(A + row * stride_a + h, h < H, 0.0)
    b = tl.load(B + row * stride_b + h, h < N * H, 0.0)
    if Upper is not None:
        a = tl.minimum(a.to(tl.float32), tl.load(Upper + h, h < H, 0.0)).to(A.dtype.element_ty)
    x = a.to(tl.float32) + tl.load(Dt + h, h < H, 0.0).to(tl.float32)
    softplus = tl.maximum(x, 0.0) + tl.extra.cuda.libdevice.log1p(tl.exp(-tl.abs(x)))
    decay = tl.exp(-tl.exp(tl.load(Log + h, h < H, 0.0).to(tl.float32)) * softplus)
    beta = tl.sigmoid(b.to(tl.float32))
    tl.store(Decay + row * H + h, decay, h < H)
    tl.store(Beta + row * N * H + h, beta, h < N * H)


def prepare_packed(layer, mixed, a, b, n):
    tokens = mixed.shape[0]
    assert a.shape == (tokens,24) and b.shape == (tokens,72)
    assert a.stride(-1)==b.stride(-1)==1
    v,k,q=mixed.view(-1).split([tokens*d for d in (4608,9216,3072)])
    decay=torch.empty((tokens,24),device=a.device,dtype=torch.float32)
    beta=torch.empty((tokens,72),device=b.device,dtype=torch.float32)
    if tokens:
        _prefill_gates[(tokens,)](a,b,layer.decay_upper,layer.A_log,layer.dt_bias,decay,beta,a.stride(0),b.stride(0),24,3,128)
    return q.view(tokens,24,128),k.view(tokens,3,24,128),v.view(tokens,3,24,64),decay,beta.view(-1,24)


@triton.jit
def _make_table(cu, table, t, block: tl.constexpr):
    # Allocate ceil(t/16) + batch entries. Every sequence owns
    # [floor(start/16)+i, floor(end/16)+i+1); at most one spare row.
    i = tl.program_id(0)
    start = tl.load(cu+i)
    end = tl.load(cu+i+1)
    if start < 0 or end < start or end > t:
        return
    row = start // 16 + i
    for j in range(0, end // 16 - start // 16 + 1, block):
        offset=j+tl.arange(0,block)
        addr=table+(row+offset)*2
        mask=offset <= end // 16 - start // 16
        tl.store(addr,tl.where(offset*16 < end-start,i,-1),mask)
        tl.store(addr+1,offset,mask)


@triton.jit(do_not_specialize=["num_cache_lines"])
def _causal_conv1d_fwd_kernel(  # continuous batching
    # Pointers to matrices
    x_ptr,  # (dim, cu_seqlen) holding `batch` of actual sequences + padded sequences
    w_ptr,  # (dim, width)
    bias_ptr,
    initial_states_ptr,  # conv_states_ptr
    cache_indices_ptr,  # conv_state_indices_ptr
    has_initial_states_ptr,
    query_start_loc_ptr,
    o_ptr,  # (dim, seqlen) - actually pointing to x_ptr
    block_table_ptr,  # (num_blocks, 2) int32 (seq, chunk) rows; USE_BLOCK_TABLE only
    # Matrix dimensions
    dim: tl.constexpr,
    total_tokens: tl.int32,  # cu_seqlen
    # Runtime and unspecialized: a staged copy of the state pool is sized by the
    # batch, so a constexpr here recompiles for every batch size.
    num_cache_lines,
    num_seqs,
    # Strides
    stride_x_seq: tl.constexpr,  # stride to get to next sequence,
    stride_x_dim: tl.constexpr,  # stride to get to next feature-value,
    stride_x_token: tl.constexpr,  # stride to get to next token (same feature-index, same sequence-index)
    stride_w_dim: tl.constexpr,  # stride to get to next dim-axis value
    stride_w_width: tl.constexpr,  # stride to get to next width-axis value
    stride_istate_seq: tl.constexpr,
    stride_istate_dim: tl.constexpr,
    stride_istate_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_INITIAL_STATES: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_BLOCK_TABLE: tl.constexpr = False,
    OUTPUT_SPLIT_SIZE: tl.constexpr = 0,
):
    conv_states_ptr = initial_states_ptr
    conv_state_indices_ptr = cache_indices_ptr
    stride_conv_state_seq = stride_istate_seq
    stride_conv_state_dim = stride_istate_dim
    stride_conv_state_tok = stride_istate_token
    state_len = (
        KERNEL_WIDTH - 1
    )  # can be passed via argument if it's not the same as this value

    # one program handles one chunk in a single sequence
    # rather than mixing sequences - to make updating initial_states across sequences efficiently

    if USE_BLOCK_TABLE:
        # CUDA-graph safe launch: the grid is a fixed upper bound on the
        # (sequence, BLOCK_M-chunk) pairs of a token bucket and each program
        # reads its pair from the table; padded rows carry pad_slot_id.
        idx_block = tl.program_id(0)
        idx_seq = tl.load(block_table_ptr + idx_block * 2)
        chunk_offset = tl.load(block_table_ptr + idx_block * 2 + 1)
    else:
        # single-sequence id
        idx_seq = tl.program_id(0)
        chunk_offset = tl.program_id(1)

    # BLOCK_N elements along the feature-dimension (channel)
    idx_feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)

    if idx_seq < 0 or idx_seq >= num_seqs:
        return

    sequence_start_index = tl.load(query_start_loc_ptr + idx_seq)
    sequence_end_index = tl.load(query_start_loc_ptr + idx_seq + 1)
    # find the actual sequence length
    if sequence_start_index < 0 or sequence_end_index > total_tokens or sequence_end_index <= sequence_start_index:
        return
    if chunk_offset < 0 or chunk_offset >= tl.cdiv(total_tokens,16):
        return
    seqlen = sequence_end_index - sequence_start_index

    token_offset = BLOCK_M * chunk_offset
    segment_len = min(BLOCK_M, seqlen - token_offset)

    if segment_len <= 0:
        return

    # base of the sequence
    x_base = (
        x_ptr
        + sequence_start_index.to(tl.int64) * stride_x_token
        + idx_feats * stride_x_dim
    )  # [BLOCK_N,]

    if IS_CONTINUOUS_BATCHING:
        # cache_idx
        conv_state_batch_coord = tl.load(conv_state_indices_ptr + idx_seq).to(tl.int64)
    else:
        # cache_idx
        conv_state_batch_coord = idx_seq
    if USE_PAD_SLOT:  # noqa
        if conv_state_batch_coord < 0 or conv_state_batch_coord >= num_cache_lines:
            # not processing as this is not the actual sequence
            return
    conv_states_base = (
        conv_states_ptr
        + (conv_state_batch_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )  # [BLOCK_N,]

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]

    # Does 2 things:
    # 1. READ prior-block init-state data - [done by every Triton programs]
    # 2. update conv_state with new data [only by the Triton program handles chunk_offset=0]
    if chunk_offset == 0:
        # read from conv_states
        load_init_state = False
        if HAS_INITIAL_STATES:  # the new HAS_INITIAL_STATES
            load_init_state = tl.load(has_initial_states_ptr + idx_seq).to(tl.int1)
        if load_init_state:
            # load from conv_states. Cast to x's dtype so col* keep a single
            # dtype across the whole kernel: when x is fp16 but the conv-state
            # cache is bf16 (e.g. MiniCPM-V GDN prefill), the chunk_offset==0
            # branch would otherwise produce bf16 cols while the chunk_offset>0
            # else branch (and the sliding-window reassignment) produce fp16,
            # which trips Triton's if/else phi type check on col0.
            x_elem_ty = x_ptr.dtype.element_ty
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            mask_w = idx_feats < dim
            if KERNEL_WIDTH == 2:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 3:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 4:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
            if KERNEL_WIDTH == 5:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col3 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
                conv_states_ptrs = prior_tokens - 3 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0).to(x_elem_ty)
        else:
            # prior-tokens are zeros (same x dtype as every other col* source)
            if KERNEL_WIDTH >= 2:  # STRATEGY1
                # first chunk and does not have prior-token, so just set to 0
                col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 3:  # STRATEGY1
                col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 4:  # STRATEGY1
                col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 5:  # STRATEGY1
                col3 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

        # STEP 2:
        # here prepare data for updating conv_state
        if (
            state_len <= seqlen
        ):  # SMALL_CACHE=True (only move part of 'x' into conv_state cache)
            # just read from 'x'
            # copy 'x' data to conv_state
            # load only 'x' data (and set 0 before 'x' if seqlen < state_len)
            idx_tokens_last = (seqlen - state_len) + tl.arange(
                0, NP2_STATELEN
            )  # [BLOCK_M]
            x_ptrs = (
                x_ptr
                + (
                    (sequence_start_index + idx_tokens_last).to(tl.int64)
                    * stride_x_token
                )[:, None]
                + (idx_feats * stride_x_dim)[None, :]
            )  # [BLOCK_M,BLOCK_N,]
            mask_x = (
                (idx_tokens_last >= 0)[:, None]
                & (idx_tokens_last < seqlen)[:, None]
                & (idx_feats < dim)[None, :]
            )  # token-index  # token-index  # feature-index
            loaded_x = tl.load(x_ptrs, mask_x, 0.0)
            new_conv_state = tl.load(x_ptrs, mask_x, 0.0)
            idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]
            conv_states_ptrs_target = (
                conv_states_base[None, :]
                + (idx_tokens_conv * stride_conv_state_tok)[:, None]
            )

            mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[None, :]
            tl.debug_barrier()  #  NOTE: use this due to bug in Triton compiler
            tl.store(conv_states_ptrs_target, new_conv_state, mask)

        else:
            if load_init_state:
                # update conv_state by shifting left, i.e. take last few cols from conv_state + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                conv_states_ptrs_source = (
                    conv_states_ptr
                    + (conv_state_batch_coord * stride_conv_state_seq)
                    + (idx_feats * stride_conv_state_dim)[None, :]
                    + ((idx_tokens_conv + seqlen) * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (
                    (conv_state_batch_coord < num_cache_lines)
                    & ((idx_tokens_conv + seqlen) < state_len)[:, None]
                    & (idx_feats < dim)[None, :]
                )
                conv_state = tl.load(conv_states_ptrs_source, mask, other=0.0)

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                loaded_x = tl.load(x_ptrs, mask_x, 0.0)

                tl.debug_barrier()  # need this due to the bug in tl.where not enforcing this when data is the result of another tl.load
                new_conv_state = tl.where(
                    mask, conv_state, loaded_x
                )  # BUG in 'tl.where'  which requires a barrier before this
                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)
            else:  # load_init_state == False
                # update conv_state by shifting left, BUT
                # set cols prior to 'x' as zeros + cols from 'x'
                idx_tokens_conv = tl.arange(0, NP2_STATELEN)  # [BLOCK_M]

                VAL = state_len - seqlen

                x_ptrs = (
                    x_base[None, :]
                    + ((idx_tokens_conv - VAL) * stride_x_token)[:, None]
                )  # [BLOCK_M, BLOCK_N]

                mask_x = (
                    (idx_tokens_conv - VAL >= 0)[:, None]
                    & (idx_tokens_conv - VAL < seqlen)[:, None]
                    & (idx_feats < dim)[None, :]
                )  # token-index  # token-index  # feature-index
                new_conv_state = tl.load(x_ptrs, mask_x, 0.0)

                conv_states_ptrs_target = (
                    conv_states_base
                    + (idx_tokens_conv * stride_conv_state_tok)[:, None]
                )  # [BLOCK_M, BLOCK_N]
                mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[
                    None, :
                ]
                tl.store(conv_states_ptrs_target, new_conv_state, mask)

    else:  # chunk_offset > 0
        # read prior-token data from `x`
        load_init_state = True
        prior_tokens = x_base + (token_offset - 1).to(tl.int64) * stride_x_token
        mask_w = idx_feats < dim
        if KERNEL_WIDTH == 2:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 3:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 4:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 5:
            # ruff: noqa: F841
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col3 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 3 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")

    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    x_base_1d = x_base + token_offset.to(tl.int64) * stride_x_token  # starting of chunk

    # PRE-LOAD WEIGHTS
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 5:
        w_col4 = tl.load(w_base + 4 * stride_w_width, mask_w, other=0.0)
    # x * w promotes x to fp32 when the weights are fp32: do it once per input
    # instead of once per tap. Other dtype pairs multiply as loaded.
    W_FP32: tl.constexpr = w_col0.dtype == tl.float32
    if W_FP32:
        col0 = col0.to(tl.float32)
        if KERNEL_WIDTH >= 3:
            col1 = col1.to(tl.float32)
        if KERNEL_WIDTH >= 4:
            col2 = col2.to(tl.float32)
        if KERNEL_WIDTH >= 5:
            col3 = col3.to(tl.float32)
    mask_x_1d = idx_feats < dim
    # Input rows are loaded 8 tokens ahead of use, from a ring the static unroll
    # turns into register renaming. The compiler cannot prove x and the output do
    # not alias, so it does not hoist a row's load above the previous token's store.
    r0 = tl.load(x_base_1d, mask=mask_x_1d, other=0.0)
    r1 = tl.load(
        x_base_1d + 1 * stride_x_token, mask=mask_x_1d & (1 < segment_len), other=0.0
    )
    r2 = tl.load(
        x_base_1d + 2 * stride_x_token, mask=mask_x_1d & (2 < segment_len), other=0.0
    )
    r3 = tl.load(
        x_base_1d + 3 * stride_x_token, mask=mask_x_1d & (3 < segment_len), other=0.0
    )
    r4 = tl.load(
        x_base_1d + 4 * stride_x_token, mask=mask_x_1d & (4 < segment_len), other=0.0
    )
    r5 = tl.load(
        x_base_1d + 5 * stride_x_token, mask=mask_x_1d & (5 < segment_len), other=0.0
    )
    r6 = tl.load(
        x_base_1d + 6 * stride_x_token, mask=mask_x_1d & (6 < segment_len), other=0.0
    )
    r7 = tl.load(
        x_base_1d + 7 * stride_x_token, mask=mask_x_1d & (7 < segment_len), other=0.0
    )
    for idx_token in tl.static_range(BLOCK_M):
        # Uniform per program: a short segment skips the rest of the unrolled tokens.
        if idx_token < segment_len:
            x_new = r0
            if W_FP32:
                x_new = r0.to(tl.float32)
            r0, r1, r2, r3, r4, r5, r6 = r1, r2, r3, r4, r5, r6, r7
            if idx_token + 8 < BLOCK_M:
                r7 = tl.load(
                    x_base_1d + (idx_token + 8) * stride_x_token,
                    mask=mask_x_1d & (idx_token + 8 < segment_len),
                    other=0.0,
                )
            # Taps accumulate oldest first.
            if KERNEL_WIDTH == 2:
                acc = acc_preload + col0 * w_col0 + x_new * w_col1
                col0 = x_new
            elif KERNEL_WIDTH == 3:
                acc = acc_preload + col0 * w_col0 + col1 * w_col1 + x_new * w_col2
                col0, col1 = col1, x_new
            elif KERNEL_WIDTH == 4:
                acc = (
                    acc_preload
                    + col0 * w_col0
                    + col1 * w_col1
                    + col2 * w_col2
                    + x_new * w_col3
                )
                col0, col1, col2 = col1, col2, x_new
            else:
                acc = (
                    acc_preload
                    + col0 * w_col0
                    + col1 * w_col1
                    + col2 * w_col2
                    + col3 * w_col3
                    + x_new * w_col4
                )
                col0, col1, col2, col3 = col1, col2, col3, x_new

            if SILU_ACTIVATION:
                acc = acc / (1 + tl.exp(-acc))
            output_token = (sequence_start_index + token_offset + idx_token).to(
                tl.int64
            )
            # Pack the three unequal planes V/K/Q without a second memory pass.
            group_start = tl.where(idx_feats < 4608, 0, tl.where(idx_feats < 13824, 4608, 13824))
            pitch = tl.where(idx_feats < 4608, 4608, tl.where(idx_feats < 13824, 9216, 3072))
            o_ptrs = o_ptr + group_start.to(tl.int64) * total_tokens + output_token * pitch + (idx_feats - group_start)
            tl.store(o_ptrs, acc, mask=mask_x_1d)

def packed_conv(x,weight,bias,conv_states,query_start_loc,seq_lens_cpu,cache_indices=None,has_initial_state=None,activation='silu',block_table=None,**kw):
    dim,t=x.shape
    assert dim==16896 and conv_states.shape[1:]==(dim,3)
    bs=query_start_loc.numel()-1
    assert query_start_loc.is_contiguous() and cache_indices.is_contiguous() and cache_indices.numel()>=bs
    if has_initial_state is not None:
        assert has_initial_state.is_contiguous() and has_initial_state.numel()>=bs
    out=torch.empty((t,dim),device=x.device,dtype=x.dtype)
    if t==0 or bs==0: return out.t()
    if block_table is None and bs>1:
        # Build from live device offsets so graph replay isn't tied to
        # capture-time host lengths. No padded grid proportional to bs*t.
        block_table=torch.full((triton.cdiv(t,16)+bs,2),-1,device=x.device,dtype=torch.int32)
        _make_table[(bs,)](query_start_loc,block_table,t,128)
    if block_table is not None:
        assert block_table.is_contiguous() and block_table.shape[1]==2
        grid=(block_table.shape[0],1,dim//256)
    else:
        grid=(1,triton.cdiv(t,16),dim//256)
    _causal_conv1d_fwd_kernel[grid](
        x,weight,bias,conv_states,cache_indices,has_initial_state,query_start_loc,out,block_table,
        dim,t,len(conv_states),bs,0,*x.stride(),*weight.stride(),*conv_states.stride(),0,1,dim,-1,
        bias is not None,4,activation in ['silu','swish',True],has_initial_state is not None,True,True,True,4,16,256,
        USE_BLOCK_TABLE=block_table is not None,num_stages=2,num_warps=2)
    return out.t()


_orig_extend=None

def make_packed(original):
    global _orig_extend
    import sglang.srt.layers.attention.linear.gdp_backend as be
    if _orig_extend is None:
        fn=be.GDPAttnBackend.forward_extend
        packed_extend=types.FunctionType(fn.__code__,dict(fn.__globals__,causal_conv1d_fn=packed_conv,prepare_gdp=prepare_packed),fn.__name__,fn.__defaults__,fn.__closure__)
        @functools.wraps(fn)
        def extend(self,layer,forward_batch,mixed_qkv,a,b,**kwargs):
            f=fn
            if (not forward_batch.forward_mode.is_target_verify() and self.fused_gdp
                and (self.num_householder,layer.num_v_heads,layer.head_k_dim,layer.head_v_dim)==(3,24,128,64)
                and mixed_qkv.shape[1]==16896 and layer.conv_weights.shape==(16896,4)
                and a.shape==(mixed_qkv.shape[0],24) and b.shape==(mixed_qkv.shape[0],72)):
                f=packed_extend
            return f(self,layer,forward_batch,mixed_qkv,a,b,**kwargs)
        _orig_extend=fn
        be.GDPAttnBackend.forward_extend=extend
    @functools.wraps(original)
    def forward(*a,**kw):return original(*a,**kw)
    return forward


def clear_packed():
    global _orig_extend
    if _orig_extend is not None:
        import sglang.srt.layers.attention.linear.gdp_backend as be
        be.GDPAttnBackend.forward_extend=_orig_extend
        _orig_extend=None

"""Scheduled, four-head FP8 packed index logits for Mistral 5 Nano on B300.

Only targets SparseMqaAttnBackend._topk_slots on this model. Its quantizer
writes exact zero Q and weight in padded heads 4..31. H4 with FP32 reduction
preserves the legacy kernel's four independent FP32 partial sums, while
processing 32 query rows per 128-head tile. Scheduling distributes the KV
span across the full grid even when the packed prefill has very few rows.
Paged decode and all attention, top-k, and cache logic are unchanged.
"""
import sys
import torch

_orig = None
_caller = None


def _packed(q, kv, weights, ks, ke, clean_logits=False, max_seqlen_k=0):
    import deep_gemm as dg
    if (sys._getframe(1).f_code is _caller and not clean_logits and
            not max_seqlen_k and q.shape[1:] == (32, 128) and
            q.dtype == torch.float8_e4m3fn and weights.dtype == torch.float32):
        schedule = dg.get_mqa_logits_metadata_legacy(ks, ke, kv[0].shape[0], 4)
        return dg.fp8_fp4_mqa_logits_legacy(
            q[:, :4].contiguous(), kv, weights[:, :4].contiguous(), ks, ke,
            False, 0, torch.float32, schedule)
    return _orig(q, kv, weights, ks, ke, clean_logits, max_seqlen_k)


def make_h4(original):
    import deep_gemm as dg
    from sglang.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
    from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer
    global _orig, _caller
    indexers = [m for m in original.__self__.modules() if isinstance(m, MistralLarge5Indexer)]
    if not indexers or not all((m.n_heads, m.padded_heads, m.head_dim) == (4, 32, 128) for m in indexers):
        raise ValueError('requires the four-head Mistral 5 indexer')
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError('validated for B300 only')
    _caller = SparseMqaAttnBackend._topk_slots.__code__
    _orig = dg.fp8_mqa_logits
    dg.fp8_mqa_logits = _packed
    return original


def make_layer_forward(original):
    return original


def clear_h4():
    import deep_gemm as dg
    if _orig is not None:
        dg.fp8_mqa_logits = _orig


def make_forward(original):
    return make_packed(make_h4(original))

def teardown():
    clear_packed()
    clear_h4()

# The overwhelmingly common single-row tracked prefill produces a two-part
# plan with contiguous token ranges [0,cut), [cut,n). Avoid 10 gathers and
# 2 scatters per GDP layer. Call the same two FlashInfer cuDNN passes with
# the same cache slots, checkpoint copies, gates and sequence descriptors.
_h4_make, _h4_reset = make_forward, teardown
_orig_split = None


def _split(self, query, key, value, alpha, beta, ssm_states, cache_indices, plan):
    if (cache_indices.numel() != 1 or self.prefill_backend != 'cudnn'
            or not self.fused_gdp or not query.is_contiguous()
            or not key.is_contiguous() or not value.is_contiguous()
            or not alpha.is_contiguous() or not beta.is_contiguous()):
        return _orig_split(self, query, key, value, alpha, beta, ssm_states, cache_indices, plan)
    from flashinfer.cudnn import cudnn_chunk_gated_delta_product as gdp
    t, n, heads, d = key.shape
    cut = plan.first_tokens.numel()
    assert 0 < cut < t and cut + plan.second_tokens.numel() == t
    key = key.view(t*n, heads, d)
    value = value.view(t*n, heads, -1)
    beta = beta.view(t*n, -1)
    out = query.new_empty((t, heads, value.size(-1)))
    def part(lo, hi, slots, cu):
        gdp(q=query[lo:hi], k=key[lo*n:hi*n], v=value[lo*n:hi*n],
            g=alpha[lo:hi], beta=beta[lo*n:hi*n], num_householder=n,
            initial_state=ssm_states, output_final_state=True, output_state=ssm_states,
            cu_seqlens=cu.to(torch.int32), use_qk_l2norm_in_kernel=True,
            output=out[lo:hi], state_indices=slots.to(torch.int32).contiguous())
    part(0, cut, cache_indices, plan.first_cu_seqlens)
    ssm_states[plan.split_dst] = ssm_states[plan.split_src]
    part(cut, t, plan.split_src, plan.second_cu_seqlens)
    return out


def make_forward(original):
    global _orig_split
    from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
    result = _h4_make(original)
    _orig_split = GDPAttnBackend._prefill_split
    GDPAttnBackend._prefill_split = _split
    return result


def teardown():
    from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
    if _orig_split is not None:
        GDPAttnBackend._prefill_split = _orig_split
    _h4_reset()

# Single-GPU NEXTN with SparseMqaMultiStepDraftBackend (Mistral 5).
# Permit overlap of the next schedule with the current verify. The multi-step
# wrapper never reads host sequence lengths except to choose dense graphs.
# Leave that choice alone whenever a dense replay could be selected.
_gaps_make_base, _gaps_undo_base = make_forward, teardown
_gaps_run = None
_gaps_mask = False


def make_forward(original):
    global _gaps_run, _gaps_mask
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.overlap_utils import decide_needs_cpu_seq_lens
    from sglang.srt.layers.attention.sparse_mqa_backend import (
        SparseMqaAttnBackend, SparseMqaMultiStepDraftBackend,
    )
    out = _gaps_make_base(original)
    old_run = Scheduler.run_batch
    threshold = None

    def run(scheduler, batch, *args, **kwargs):
        nonlocal threshold
        if threshold is None:
            threshold = -1
            backends = getattr(scheduler.draft_worker, 'spec_v2_attn_backends', ())
            if len(backends) == 3 and isinstance(backends[1], SparseMqaMultiStepDraftBackend):
                target, chain, extend = backends
                steps = chain.attn_backends
                if (steps and isinstance(extend, SparseMqaAttnBackend)
                    and not decide_needs_cpu_seq_lens((target, extend, *steps))):
                    threshold = max(b.index_topk for b in (extend, *steps))
        if (threshold >= 0 and batch.forward_mode.is_decode()
            and any(len(r.origin_input_ids) > threshold for r in batch.reqs)):
            relay = scheduler.future_map
            prev = relay.needs_cpu_seq_lens
            relay.needs_cpu_seq_lens = False
            try:
                return old_run(scheduler, batch, *args, **kwargs)
            finally:
                relay.needs_cpu_seq_lens = prev
        return old_run(scheduler, batch, *args, **kwargs)

    _gaps_run = old_run
    Scheduler.run_batch = run
    if True:  # chain mask
        from sglang.srt.layers.attention.verify_mask import VerifyMask, TreeMaskMode
        # Sparse MQA uses causal query positions and never reads a tree mask.
        # Route top-1 through build_chain_tree; no retained buffer on teardown.
        assert 'verify_mask' not in vars(SparseMqaAttnBackend)
        mask = VerifyMask(buffer=torch.empty(0, dtype=torch.bool, device='cuda'),
                          mode=TreeMaskMode.QLEN_ONLY, max_bs=0, is_read=False)
        SparseMqaAttnBackend.verify_mask = property(lambda self: mask)
        _gaps_mask = True
    return out


def teardown():
    global _gaps_run, _gaps_mask
    if _gaps_run is not None:
        from sglang.srt.managers.scheduler import Scheduler
        Scheduler.run_batch = _gaps_run
        _gaps_run = None
    if _gaps_mask:
        from sglang.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
        del SparseMqaAttnBackend.verify_mask
        _gaps_mask = False
    _gaps_undo_base()
