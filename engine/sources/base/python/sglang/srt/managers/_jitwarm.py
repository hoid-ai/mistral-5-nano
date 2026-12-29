# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Before-ready kernel launches on private scratch for M5 Nano / TP1 / B300."""
import time
import torch


def _conv(ax):
    from sglang.srt.layers.attention.linear.gdp_backend import causal_conv1d_fn
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.models.nemotron_shortcut import NemotronShortcutGDPMixer

    runner = ax.runner
    mixer = next(m for m in runner.model.modules() if isinstance(m, NemotronShortcutGDPMixer))
    layer = mixer.attn
    view = runner.token_to_kv_pool.layer_router.read(layer.layer_id, STATE_PART)
    state = view.view.mamba2_layer_cache(view.view_layer_id).conv[0]
    conv = getattr(ax.module, 'packed_conv', causal_conv1d_fn)
    # Triton specializes on unit, 16-aligned and other token/batch counts.
    # PHS also specializes on block-table presence (batch > 1).
    for b in ((1, 2, 16) if conv is not causal_conv1d_fn else (1,)):
        for tokens in ((1, 17, 32) if b == 1 else (17, 32)):
            sizes = [tokens - b + 1] + [1] * (b - 1)
            offsets = torch.tensor([0] + sizes, device='cuda').cumsum(0, dtype=torch.int32)
            projected = torch.zeros((tokens, sum(mixer.split_sizes)), device='cuda', dtype=torch.bfloat16)
            mixed = projected.split(mixer.split_sizes, dim=-1)[1]
            scratch = torch.empty_strided((b, *state.shape[1:]), state.stride(), device='cuda', dtype=state.dtype)
            conv(mixed.T, layer.conv_weights, layer.bias, conv_states=scratch.zero_(),
                 query_start_loc=offsets, seq_lens_cpu=sizes, activation=layer.activation,
                 cache_indices=torch.arange(b, device='cuda', dtype=torch.int32),
                 has_initial_state=torch.zeros(b, device='cuda', dtype=torch.bool))


def _gather(cap):
    from sglang.kernels.ops.kvcache.dsa_index_k_cache import _get_k_and_s_triton
    from sglang.srt.mem_cache.sparse_mqa_kv_pool import INDEX_PAGE, INDEX_HEAD_DIM

    # Packed K/S is used above 2048 tokens. Specializations are the rounded
    # batch size and divisibility of the page-table width, not length itself.
    buf = torch.zeros((1, INDEX_PAGE * (INDEX_HEAD_DIM + 4)), device='cuda', dtype=torch.uint8)
    for i in range((cap - 1).bit_length() + 1):
        b = 1 << i
        lens = torch.ones(b, device='cuda', dtype=torch.int32)
        for cols in (16, 17):
            table = torch.zeros((b, cols), device='cuda', dtype=torch.int32)
            _get_k_and_s_triton(buf, table, lens, b, 1, INDEX_PAGE, INDEX_HEAD_DIM)


def _warm_div_argmax(vocab, cap):
    from sglang.kernels.ops.speculative.row_argmax import div_argmax

    # Match spec_utils' single unseeded Gumbel proposal, without drawing
    # random numbers. Row count enters the grid only, except for the
    # 4096/8192 block transition at 256 rows. Cover 1..4 rows per request
    # at full concurrency, even for short chains that skip draft capture.
    x = torch.ones((4 * cap, vocab), device='cuda', dtype=torch.float32)
    q = torch.ones_like(x)
    for rows_per_request in (1, 2, 3, 4):
        rows = cap * rows_per_request
        div_argmax(x[:rows], q[:rows], divisor_min=torch.finfo(torch.float32).tiny,
                   ignore_nan=True)


def _draft(width, vocab, cap, block):
    from sglang.kernels.ops.speculative import multi_cta_verify_sampling as tree
    from sglang.kernels.ops.speculative.eagle import prepare_draft_extend_layout
    from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton
    from sglang.srt.speculative.eagle_utils import _verify_outputs

    # Materialize the deterministic tree sampler on this worker too. Block
    # verification normally dispatches to the Triton chain kernels instead.
    tree._jit_module(4, True)
    for b in (1, 2, 16):
        seq = torch.full((b,), width, dtype=torch.int64, device='cuda')
        prepare_draft_extend_layout(seq, width, False)
    if not block:
        return
    _warm_div_argmax(vocab, cap)
    # Rejection sampling splits the reduction below batch 128; the permitted
    # maximum batch also needs the classic specialization. Use deterministic
    # synthetic coins: the real serving RNG and graph inputs are untouched.
    for b in ((2, 128) if cap >= 128 else (2,)):
        ids = torch.arange(b * width, device='cuda').reshape(b, width)
        probs = torch.full((b, width, vocab), 1 / vocab, device='cuda', dtype=torch.float32)
        coins = torch.full((b, width), .5, device='cuda', dtype=torch.float32)
        predict, accept, count, _ = _verify_outputs(rows=b * width, bs=b, depth=width,
                                                    device='cuda', packed=False)
        chain_speculative_sampling_triton(
            predict, accept, count, ids, ids, None, None, coins, coins[:, 0].contiguous(),
            probs, probs, 1.0, 1.0, True, block_verification=True)


@torch.inference_mode()
def prewarm_other(ax):
    from sglang.srt.runtime_context import get_schedule, get_spec
    start = time.monotonic()
    _conv(ax)
    cap = get_schedule().max_running_requests
    _gather(cap)
    # The standard startup prompt is greedy. Compile and occupancy-check
    # every dispatch candidate for the first non-greedy softmax as well.
    from sglang.kernels.ops.sampling.softmax_jit import softmax
    softmax(torch.zeros((1, ax.runner.model_config.vocab_size),
                        dtype=torch.float32, device='cuda'))
    spec = get_spec()
    if spec.speculative_num_draft_tokens:
        # The NEXTN input projection has K=2*3072. At 342+ rows
        # (M*K/32 >= 65536) FlashInfer selects a distinct two-thread
        # SF quantizer that short draft graph captures can miss.
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize
        flashinfer_mxfp8_quantize(torch.zeros((512, 6144), dtype=torch.bfloat16, device='cuda'))
        _draft(spec.speculative_num_draft_tokens, ax.runner.model_config.vocab_size,
               cap, spec.speculative_use_block_verification)
    torch.cuda.current_stream().synchronize()
    print('JIT-WARM complete, elapsed_s', round(time.monotonic() - start, 3), flush=True)
