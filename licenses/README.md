# Licences and attribution

Copyright 2026 Hoid Inc.

This repository distributes source and build recipes. Hoid's original kernels,
integration code and modifications are Apache-2.0. Upstream source headers and
notices are retained. Downloaded dependencies and model files remain under
their respective terms. `sources.txt` records the sources of the accompanying
licence texts.

| Work | Where used | Licence / provenance |
|---|---|---|
| SGLang | Patched server and kernel integration | Apache-2.0; commit `18d1810b87b183902d357d70e200fa4756aca8c8`; retained licence |
| vLLM | Adapted packed causal-convolution implementation; reproduction baseline | Apache-2.0; baseline `20a55dfe0f4bf30a7a519990d9515922264f5772`; adapted file headers refer to upstream `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |
| causal-conv1d | Adapted causal-convolution implementation | BSD-3-Clause; upstream `causal_conv1d/causal_conv1d_interface.py`; retained upstream licence |
| FlashInfer | MoE, quantization and other runtime kernels | Apache-2.0 with additional upstream notices; version 0.7.8 |
| FlashMLA | Sparse attention runtime | MIT; build script pins `11b800c5f007bb8a9db222df26c30a821d097746` |
| CUTLASS | FlashMLA build dependency | BSD-3-Clause; FlashMLA gitlink `2c85f497547eb441f0fe80bfb0fb2e6f9add1719`; retained licence from that exact revision |
| CuTe DSL (`nvidia-cutlass-dsl`) | Runtime kernel compilation | Proprietary NVIDIA Software License Agreement, version 4.8.0. Exact wheel licence retained as `nvidia-cutlass-dsl-LICENSE`. Section 1.1(d) has limited incorporated Python-source distribution rights; its developer tools are for internal use except as expressly permitted by that agreement. No wheel is included |
| CUDA toolkit, cuDNN and NVIDIA image libraries | Compiler and runtime | Separate NVIDIA terms; no binaries included in this source inventory. The build recipe retrieves upstream components under their own terms |
| PyTorch, Triton, Transformers, mistral-common, xgrammar, DeepGEMM and tokenizer dependencies | Runtime dependency tree | Installed upstream, not copied as source here. Downloaded packages retain their upstream licences and bundled notices |
| InferenceX | Optional benchmark client | Apache-2.0 at `dc3e0018f4e00657b4359faba7659e379422b0f4`; retained licence |
| agentx-harness | Optional benchmark dependency | Apache-2.0; exact 1.1.3 wheel LICENSE and ATTRIBUTIONS.md retained, including bundled third-party notices |
| AgentX trace dataset | Downloaded separately | Upstream dataset card declares Apache-2.0; no traces included |

## Model

No weights or model files are redistributed. Download
[mistralai/NemoChonk-Nano-95B-A7B-Preview at the pinned revision](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
under its [separate licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md).
The supplied licence is the Mistral 5 Ecosystem Open-Weight License. It requires
a separate commercial licence for model-as-a-service businesses and for
licensees whose aggregate affiliate revenue exceeds US$1 billion over any
consecutive 12 months, subject to its stated exceptions. Review the complete
terms before using the model. Apache-2.0 does not apply to the model.

## Distribution scope

No model weights, trace contents, prebuilt wheels or container images are
included. Download and use these materials under their separate terms.
Mandatory upstream attribution is retained in source and the accompanying
licence texts.

## Source correspondence

`source-inventory.json` inventories extracted sources by content hash.
The packed-convolution files retain vLLM and causal-conv1d notices.
SGLang model copies retain SGLang copyright and licence headers and identify
Hoid's integration changes. Other extracted kernels and integration fragments
are Hoid project work, distributed under Apache-2.0, with attribution in NOTICE.
Source hashes and the measured-build correspondence are recorded with the
engine sources.

The dataset licence declaration was checked on 2026-12-29 in the
[upstream dataset card](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/main/README.md).
The model terms were checked against the supplied licence text. The linked
pinned repository licence remains authoritative.

## Optional vLLM patch

`reproduce/vllm-pr77274.patch` is the measured vLLM comparison diff for
unmerged head `2227bd4a796a19c88c20128b4e0f3610a42051b3`, based on
`20a55dfe0f4bf30a7a519990d9515922264f5772`. Added source files retain their
vLLM Apache-2.0 SPDX headers. It imports FlashInfer and CuTe DSL; those
libraries remain under the separate terms above. The patch does not vendor
the CuTe DSL wheel or its compiler libraries. The reproduction wrapper invokes
InferenceX downloaded separately rather than vendoring its client source.
