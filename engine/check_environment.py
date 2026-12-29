# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Fail closed when the environment differs from the measured software stack."""
import importlib.metadata as m
import sys
expected = {
    'torch': '2.15.0+cu134', 'flashinfer-python': '0.7.8',
    'flashinfer-cubin': '0.7.8', 'flashinfer-jit-cache': '0.7.8+cu134',
    'flashinfer-jit-cache-sm100a': '0.7.8+cu134', 'flashinfer-jit-cache-sm103a': '0.7.8+cu134', 'sglang-kernel': '0.4.12+cu134',
    'sgl-deep-gemm': '0.3.0', 'transformers': '5.19.0',
    'xgrammar': '0.2.9', 'nvidia-cutlass-dsl': '4.8.0',
    'mistral-common': '1.13.1', 'triton': '3.9.0',
    'nvidia-cudnn-frontend': '1.35.1', 'sgl-flash-mla': '1.0.0',
}
for name, want in expected.items():
    try:
        got = m.version(name)
    except m.PackageNotFoundError:
        raise SystemExit(f'Missing package: {name}=={want}')
    if got != want:
        raise SystemExit(f'Unexpected package {name}=={got}; require {want}')
if '--packages-only' not in sys.argv:
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit('Exactly one NVIDIA B300 must be visible')
    name = torch.cuda.get_device_name(0)
    if 'B300' not in name or torch.cuda.get_device_capability(0) != (10, 3):
        raise SystemExit(f'Unsupported GPU {name}; this engine requires NVIDIA B300 (SM103)')
