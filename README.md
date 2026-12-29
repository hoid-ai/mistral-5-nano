# Mistral 5 Nano on 1× NVIDIA B300

> **Disclaimer:** This repo is experimental, not heavily tested in production. It is a research engine for **one NVIDIA B300**.

![AgentX comparison at 1–32 users on one NVIDIA B300](assets/agentx.png)

*“Hoid” is this engine on 1× NVIDIA B300. The vLLM line uses the best setup we tested at each load: unreleased [change 77274](https://github.com/vllm-project/vllm/pull/77274), head `2227bd4a`, applied on vLLM `20a55dfe` at 1–16 users; vLLM `20a55dfe` without that patch at 32. The chart shows 1–32 users; the tables also include 64. Every point is a single unofficial 20-minute AgentX run with real draft verification. The black 1.9× arrow compares output throughput per GPU with SGLang at 300 tokens/s per user, read off the lines between measured points; using also the 64-user table point, the same interpolation gives 1.2× at 200. These are interpolated throughput comparisons, not additional measurements. Blue arrows compare how many times longer vLLM and SGLang take to the first token than Hoid. At 64 users, Hoid has the slowest P90 time to first token: 1.50 s, versus vLLM 0.82 s and SGLang 1.34 s. Full tables and settings appear below.*

This engine combines pinned SGLang with specialized PTX kernels and uses the checkpoint as Mistral released it, with no added weight quantization: routed experts are MXFP4 (about 93% of parameters and 78% of the 63.3 GB); shared experts, dense feed-forward layers and sparse-attention projections are stored in BF16 with scales and run as MXFP8; GDP projections, router, embeddings, output layer and vision encoder are BF16. SGLang, vLLM and this engine load the same files. Weights are not included. Review the [model and pinned revision](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) and its separate licence before downloading.

## Build and run

Use **1× NVIDIA B300**, x86-64 Linux, a compatible NVIDIA driver, Docker and NVIDIA Container Toolkit. The scripts reject other GPUs and unexpected package versions. Install the Hugging Face CLI (`hf`), then set WEIGHT_DIR to an absolute directory for the pinned checkpoint, including tekken.json. The reference measurements used NVIDIA driver 620.70.10 and CUDA 13.4; this is a tested reference, not a claim about the oldest compatible driver. The clean-machine check below records build/startup time and observed disk use; leave additional space for Docker layers and caches.

```sh
export WEIGHT_DIR=/absolute/path/to/weights
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18 --local-dir "$WEIGHT_DIR"
docker build -t mistral-5-nano .
docker run --rm --gpus device=0 --network host --shm-size 32g \
  -v "${WEIGHT_DIR:?set WEIGHT_DIR to pinned checkpoint}:/data/model:ro" mistral-5-nano 4
```

The chosen number of users selects measured settings; it does not cap active requests. The server allows up to 128 running requests and uses the pinned checkpoint’s context limit. Supported groups are 1, 2, 4, 8, 16, 32 and 64. Use a fresh server when changing settings. The unauthenticated server binds to loopback on port 30000.

```sh
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/data/model","messages":[{"role":"user","content":"Explain speculative decoding."}],"temperature":0,"max_tokens":128}'
python3 benchmark.py
```

The one-client check uses a built-in prompt and no external dataset. It reports first-token wait, output count and decode speed from streamed events. Repeated prompts can benefit from prefix and tokenizer caches. It is a smoke test, not the AgentX workload.

## Clean-machine check

On December 29, 2026, a fresh B300 rental requested 16 CPUs and 256 GiB RAM. The main Docker image build took 571 seconds; cold server startup took 815 seconds, including compilation, autotuning and graph capture. The checkpoint was already present on a read-only mount, so these times exclude downloading weights. Peak and minimum RAM requirements were not measured.

The checkpoint occupied 63.3 GB. Major container directories occupied 52.0 GB after the test, including the benchmark environment and JIT caches; the writable root layer reported 12.6 GB used. The writable-layer figure overlaps the directory total. Allow space for both checkpoint and container files, plus Docker image layers and filesystem overhead.

The API request, dataset-free local benchmark and graph-capture check passed. A separate full four-user replay then completed with 245 successful requests and zero errors: **528 tok/s P90 per user / 272 output tok/s / 0.28 s P90 TTFT**, versus the historical **507 / 280 / 0.30** point. P90 interactivity was 4.0% higher and output throughput 2.8% lower. This is one fresh check, kept separate from the chart and historical tables. The client took 23 minutes 41 seconds including its dataset loading and warmup; its profiling duration including final completions was 1,221.5 seconds. See [the exact validation record](reproduce/validation.json).

## Differences from plain SGLang

The engine replaces selected target-model operations with specialized GDP, MoE routing/finalization, dense MLP, quantization and sparse-attention kernels. The PTX router, finalization, quantization and MLP paths cover up to 64 rows; larger shapes fall back to existing operations. Target graphs use patched operations while draft model execution remains separate. It uses grouped index verification and dual draft graphs.

Draft decoding uses a 49,152-token shortlist including an 8,192-token prefix and ASCII candidates. Draft prefill uses the full vocabulary; decode can switch to the full graph for non-ASCII inputs as implemented in the source. Draft proposals are verified against the target; a shortlist can change acceptance and speed. Three draft steps are selected for 1–4 users, two for 8–32 and one for 64. Fused draft sampling is enabled at three steps, with block verification and hybrid-cache checkpoint level 3.

The exact BPE tokenizer cache is process-local, with a 2,048 MiB accounting budget. Repeated text remains in host memory and cache hits affect timing. This is a separate cache from the model prefix cache; it is not a shared persistent store. `/flush_cache` clears the model cache; restart the server to clear the tokenizer cache. Inspect the cache implementation before using sensitive multi-tenant traffic.

## Limits

These traces were used for both tuning and measurement, with no held-out performance set. CPU pinning, batch sizes and more than three draft tokens were not tuned. The comparison columns mean **best setup we tested**, not a claim about the best possible configuration. TokenSpeed and TensorRT-LLM were not measured because no public support for this model was available at measurement time. This repository does not establish production reliability or universal numerical equivalence.

## How we measured

Server pins: SGLang `18d1810b87b183902d357d70e200fa4756aca8c8`; vLLM `20a55dfe0f4bf30a7a519990d9515922264f5772`; the patched vLLM comparison applies head `2227bd4a796a19c88c20128b4e0f3610a42051b3` on that base.

See [the reproduction guide](reproduce/README.md) for all settings, pins, selection and dataset revision evidence. The December 2026 comparison used one B300 per run across multiple rentals. The test uses InferenceX `dc3e0018f4e00657b4359faba7659e379422b0f4`, agentx-harness 1.1.3 and the AgentX conversation traces. The requested duration is 1,200 seconds; draining outstanding work makes wall time longer. A run replays parts of the dataset’s 393 conversations. The harness requests recorded output lengths with EOS ignored; the local check uses normal stop handling. Prefix reuse is part of the workload. No prompts, output text or raw traces are included here.


P90 interactivity (tok/s/user) / output throughput (tok/s/GPU) / P90 time to first token (s)

| Engine | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hoid | 557 / 187 / 0.32 | 542 / 219 / 0.31 | 507 / 280 / 0.30 | 429 / 455 / 0.23 | 388 / 641 / 0.30 | 254 / 1571 / 0.35 | 91 / 2496 / 1.50 |
| sglang | 413 / 169 / 0.61 | 414 / 196 / 0.56 | 395 / 222 / 0.71 | 335 / 423 / 0.60 | 303 / 638 / 0.72 | 201 / 1517 / 0.72 | 89 / 2237 / 1.34 |
| vllm | 354 / 164 / 0.46 | 353 / 179 / 0.52 | 352 / 208 / 0.55 | 311 / 423 / 0.50 | 264 / 633 / 0.62 | 166 / 1478 / 0.56 | 89 / 2452 / 0.82 |
| vllm-pr77274 | 395 / 167 / 0.52 | 401 / 194 / 0.48 | 381 / 235 / 0.55 | 336 / 431 / 0.48 | 278 / 634 / 0.59 | — | — |

Errors (per run)

| Engine | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hoid | 1 | 0 | 0 | 0 | 1 | 1 | 0 |
| sglang | 1 | 0 | 0 | 0 | 1 | 1 | 0 |
| vllm | 1 | 0 | 0 | 0 | 1 | 1 | 0 |
| vllm-pr77274 | 1 | 0 | 0 | 0 | 1 | — | — |

The chart’s patched vLLM points use head `2227bd4a` applied on base `20a55dfe` at 1–16 users; its 32-user point and the table’s 64-user unpatched vLLM point use `20a55dfe` without that patch. Baseline setup selection maximized the product of P90 interactivity and output throughput among the settings we tested; TTFT uses those same settings. All selected cells above are single runs. Blank cells were not measured. SGLang and vLLM columns show the **best setup we tested**. The patched vLLM head is unmerged and forced on; its MoE overlap portion does not run on B300. Reported errors are retained rather than hidden. See the reproduction guide for configuration selection.

Interactivity is the reciprocal of P90 time per output token, excluding first-token wait. Output throughput counts generated tokens over elapsed measurement time; with one GPU, per-GPU and server throughput coincide. First-token wait includes queueing and prompt work. Results depend on trace prefixes, cache reuse, acceptance and final draining.

The readable source layout produces the same 15,183 installed files as the measured installer, byte for byte. We also compiled the six PTX kernel source pairs with the same CUDA 13.4.59 toolchain and runtime flags: every extracted CUDA binary section matched by SHA-256. See [source equivalence](engine/equivalence.json) and [compiled-kernel equivalence](engine/compiled-equivalence.json). This compares new builds of measured and release source; historical measured binaries were not available for comparison.

## Quality check

The full build was **not compared directly with plain SGLang** for these quality tests. An earlier build (installer hash `9aa711f2`) was compared with plain pinned SGLang, using matching draft steps and block verification. Each completed arm answered all 1,319 GSM8K test questions once, greedily, at each of four distinct settings. The grouped user labels below share launch settings; the GSM8K client used up to 96 concurrent requests. These are not independent repeated experiments at each listed user count.

| Configuration group | Plain SGLang correct / 1,319 | Earlier build correct / 1,319 |
|---|---:|---:|
| 1, 2, 4 users | 1,276 | 1,272 |
| 8, 16 users | 1,272 | 1,278 |
| 32 users | 1,270 | 1,272 |
| 64 users | 1,272 | 1,273 |

Observed differences ranged from −0.303 to +0.455 percentage points. All paired 95% intervals included zero; these single passes do not demonstrate exact equality or one-point noninferiority across all settings. The table uses completed runs; an unsuccessful initial plain SGLang two-step attempt was retried without using a partial score.

The earlier build also ran 40 warm-prefix long-context retrieval tasks per setting, from 31,532 to 499,382 input tokens, with three synthetic codes per task. Strict exact-triple scores were:

| Configuration group | Plain SGLang / 40 | Earlier build / 40 |
|---|---:|---:|
| 1, 2, 4 users | 40 | 40 |
| 8, 16 users | 40 | 39 |
| 32 users | 40 | 40 |
| 64 users | 39 | 40 |

Both misses remain failures. The earlier build's 8/16-user miss hit the 192-token output limit and repeated codes; plain SGLang's 64-user miss contained the correct triple but failed strict final-position scoring. These small tests cannot rule out long-context regressions.

The final build in this repository was separately compared with a preceding optimized build at concurrent loads of 8, 16, 32 and 64: **578/600 GSM8K answers correct on each side**, on identical questions. Both passed **36/36 long-context retrieval tasks** (108/108 codes), at roughly 20K–160K tokens. This links the final build to earlier quality evidence; it does not replace a direct final-build comparison against plain SGLang. Vision and tool-call accuracy were not evaluated. No new quality runs were performed for this repository preparation, and none of these checks establishes production reliability or arbitrary sampling equivalence.

## Directory map

- `engine/` contains the checked installer, readable kernel and patch sources, source map and environment checks.
- `Dockerfile`, `build.sh`, `run.sh` and `settings.sh` build and launch the pinned engine.
- `benchmark.py` performs one local streaming check.
- `reproduce/` contains exact launch settings, client setup, sanitized measured scalars and table generation.
- `licenses/`, `LICENSE` and `NOTICE` record upstream terms and attribution.

## Licence

Our code is Apache-2.0; see [LICENSE](LICENSE), [NOTICE](NOTICE) and the [third-party inventory](licenses/README.md). Third-party code retains its own terms. In particular CuTe DSL uses NVIDIA terms, so this source recipe is not clearance to redistribute a built image or proprietary wheels.

Weights are never included. The pinned model has a separate Mistral 5 Ecosystem Open-Weight License. It requires a separate commercial licence for model-as-a-service businesses and for licensees and affiliates exceeding the stated revenue threshold, subject to its exceptions. Read the full [model licence](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md) before use.
