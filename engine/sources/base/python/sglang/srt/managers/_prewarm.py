# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano TP1 on B300, FlashInfer 0.7.8 / cuDNN frontend 1.35.1."""
import time


def prewarm_gdp():
    import torch
    from sglang.srt.layers.attention.linear.gdp_backend import gdp_prefill_flashinfer
    from cudnn.linear_attention.frost.kernel.gdn_chain_forward_f16 import chain_forward_cache
    from cudnn.linear_attention.frost.kernel.gdn_warmup_forward_f16 import warmup_forward_cache

    device = torch.cuda.current_device()
    if torch.cuda.get_device_properties(device).multi_processor_count != 148:
        raise RuntimeError('GDP prewarm requires B300 (148 SM)')

    # In-place indexed pool, like the live path. All scratch, no requests,
    # serving states, RNG, or prefix-cache mutation.
    def run(batch, length):
        t = batch * length
        def data(*shape):
            return torch.ones(*shape, dtype=torch.bfloat16, device=device)
        def gate(*shape):
            return torch.full(shape, 0.5, dtype=torch.float32, device=device)
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * length
        gdp_prefill_flashinfer(
            query=data(t, 24, 128), key=data(t, 3, 24, 128), value=data(t, 3, 24, 64),
            alpha=gate(t, 24), beta=gate(t * 3, 24),
            ssm_states=torch.zeros(batch, 24, 64, 128, dtype=torch.float32, device=device),
            cache_indices=slots, query_start_loc=cu, backend='cudnn',
        )
        torch.cuda.current_stream().synchronize()

    # Frost piece_chain.py / tail.py: chain at mean >=2048 and >=3 pieces
    # per sequence; tail at same mean with >=3 pieces per leftover tile.
    # A non-chain with >2*8192 rows carries a ragged group too.
    start = time.monotonic()
    with torch.inference_mode():
        for name, b, length in (
            ('uncut', 1, 64), ('chain', 1, 2048),
            ('tail', 7, 2048), ('ragged', 4, 4160), ('tail+ragged', 7, 2432),
        ):
            t0 = time.monotonic()
            run(b, length)
            print('GDP-WARM', name, 'batch', b, 'rows', b*length,
                  'elapsed_s', round(time.monotonic()-t0, 3), flush=True)
    warm = [k for k in warmup_forward_cache if k[-1] == device]
    chain = [k for k in chain_forward_cache if k[-1] == device]
    for key in warm + chain:
        print('GDP-WARM key', repr(key), flush=True)
    if len(chain) != 1 or len(warm) != 4:
        raise RuntimeError('Unexpected GDP key coverage; check FE version and model')
    print('GDP-WARM complete: 4 warmup, 1 chain; elapsed_s',
          round(time.monotonic()-start, 3), flush=True)
