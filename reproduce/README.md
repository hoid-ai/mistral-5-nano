# Reproduce the comparison on 1× NVIDIA B300

This experimental engine and unofficial AgentX replay are not a production reliability claim or an InferenceX submission. Every selected cell is a **single run**. All use one B300, TP1, the official MXFP4 model, prefix caching, no host KV offload and real draft acceptance. The model revision is `001e8a39c5a0559a4da5683056bcc5547f0a2a18`. We used the same traces for tuning and measurement, with no held-out set.

## Versions and preparation

- SGLang: `18d1810b87b183902d357d70e200fa4756aca8c8`; use the root Dockerfile for Hoid and plain SGLang.
- vLLM: `20a55dfe0f4bf30a7a519990d9515922264f5772`, image `vllm/vllm-openai@sha256:3da4b71c560f6ed863048d8cc01f4c55113ed0494f81b36714ce804d8fb40a7b`.
- Patched vLLM: same image, with the supplied `vllm-pr77274.patch` applied to a copied Python package using `prepare-vllm.sh`. This is the patch used for measurement, based on unmerged [vLLM change 77274](https://github.com/vllm-project/vllm/pull/77274), head `2227bd4a796a19c88c20128b4e0f3610a42051b3`. We forced its latency-specialized backend on. Its MoE overlap portion does not execute on B300. We do not claim this is the eventual merged implementation.
- InferenceX: `dc3e0018f4e00657b4359faba7659e379422b0f4`.
- agentx-harness: `1.1.3`; replay dataset dependencies: `datasets==5.2.0`, `huggingface-hub==1.33.0`, `pyarrow==26.0.1`.
- Dataset: [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126), revision `23f152f6f0f9399a85901b89a6458def0ef16729`, loader `semianalysis_cc_traces_weka_062126`. The Hugging Face API reports this head's last modification as `2026-06-21T17:48:50.000Z`, before the December 27 measurements; the original default-branch downloads therefore resolve to this unchanged snapshot. The scripts pin this revision by default and allow an explicit override for separate experiments.

Use a dedicated Linux B300 host. Mount the pinned weights read-only at `/data/model` in either container. Mount this repository and an output directory. Both servers bind to loopback port 30000. Install the replay client inside the container (or a separate environment that can reach its loopback endpoint):

```sh
export DATASET_REVISION=23f152f6f0f9399a85901b89a6458def0ef16729 # pinned default; optional
export BENCH_ROOT=/opt/benchmark
bash reproduce/install-client.sh
# For patched vLLM only, inside the pinned vLLM image:
bash reproduce/prepare-vllm.sh /opt/patched
export VLLM_PATCHED_ROOT=/opt/patched
```

The first installation needs internet access and dataset access. The client runs offline after installation. The installer uses a dedicated Hugging Face cache under `BENCH_ROOT/hf` by default, downloads the requested immutable snapshot, and points its local dataset `main` reference to that snapshot. It also materializes the pinned training split through `datasets.load_dataset`, then verifies the replay loader's default dataset-name call in a fresh offline interpreter, checking row count, schema and dataset fingerprint. Downloading Hub files alone does not populate this Arrow cache. The client requires this verified cache, checks the snapshot reference and runs offline. This preserves the measured loader invocation while selecting the requested files. Use a fresh cache when changing revisions.

No historical disk or clean-build timing was retained. The root README and `validation.json` record the separate December 29 clean-machine check, including observed disk use and timings. Provision enough space for the complete checkpoint, container layers, CUDA compilation caches and dataset; check their downloaded sizes before starting a rental. Plan at least 30–45 minutes per point after image/model preparation, plus potentially substantial first-time build/download time. The configured replay lasts **1,200 seconds (20 minutes)**, followed by outstanding completions. Observed full point runtimes were roughly 24–33 minutes including server startup. A complete selected matrix has 26 cells and therefore needs at least 8 h 40 min of replay time serially, before startup, compilation and draining.

## Run a cell

The optional third client argument chooses the output directory; without it a fresh timestamped directory under `/tmp` is used. Use a fresh server and a fresh result directory for each cell. Before scoring, warm each server flavour with an unscored replay to populate compilation caches, stop it, and restart it. The original measurements warmed the flavours with a short replay before the full points. Prefix caches start empty for each measured point; the SGLang client flushes the cache before replay. Do not mix points in one output directory.

```sh
# Terminal 1, in the engine's appropriate image:
bash reproduce/server.sh hoid 4
# Terminal 2, once /metrics and the server are ready:
export DATASET_REVISION=23f152f6f0f9399a85901b89a6458def0ef16729 # pinned default; optional
bash reproduce/client.sh hoid 4 /results/hoid-4
# Record paths locally; this manifest contains no prompts or model output.
printf '[{"engine":"hoid","users":4,"directory":"/results/hoid-4"}]\n' > /results/manifest.json
python3 reproduce/read-results.py /results/manifest.json > /results/scalars.json
python3 reproduce/table.py /results/scalars.json
```

For example, keep a plain SGLang container alive while restarting only its server process. This retains compilation caches across the unscored warm-up and scored run:

```sh
# Once, from the repository root on the host:
docker run -d --rm --name mistral-reproduce --gpus device=0 --network host --shm-size 32g \
  --entrypoint sleep -v "${WEIGHT_DIR:?set pinned weights directory}:/data/model:ro" \
  -v "${RESULT_DIR:?set absolute host result directory}:/results" \
  mistral-5-nano infinity
# Terminal 1: start a server process inside that persistent container.
docker exec -it mistral-reproduce bash /opt/release/reproduce/server.sh sglang 4
# Terminal 2, once the server is ready:
docker exec mistral-reproduce bash /opt/release/reproduce/install-client.sh
docker exec mistral-reproduce bash /opt/release/reproduce/client.sh sglang 4 /results/sglang-4-warm
# After this unscored warm-up, stop the server process in terminal 1 (Ctrl-C).
# Restart it with the same terminal-1 docker exec command in the same container.
# Once the new server is ready, run a scored point with a fresh output directory:
docker exec mistral-reproduce bash /opt/release/reproduce/client.sh sglang 4 /results/sglang-4
# After all points and any server restarts are finished, end the container:
docker stop mistral-reproduce
```

The historical warm-up was a short unscored replay. The example uses a full **20-minute unscored client run** to warm caches, then restarts only the server process before scoring. The shipped client always uses the same 20-minute duration; this preparation adds time. Stop any remaining server workers before restarting, and do not restart the container between warming and scoring.

For Hoid, replace `sglang 4` with `hoid 4` in both server and client invocations. For vLLM, use the pinned vLLM image, override its entrypoint with `sleep`, and mount this repository at `/opt/release:ro` in addition to the weights and result mounts above. Run `/opt/release/reproduce/server.sh vllm 4` with `docker exec`, then install and invoke the same client with `vllm 4`. Patched runs additionally require `prepare-vllm.sh` and `VLLM_PATCHED_ROOT` as shown in preparation; use `vllm-pr77274` for both server and client. Pass that variable with `docker exec -e VLLM_PATCHED_ROOT=/opt/patched` when starting the patched server. Preserve the same container throughout warm-up and scoring, and explicitly stop it when finished.

The checked-in `measured.json` contains only sanitized scalar measurements. `python3 reproduce/table.py` regenerates the historical README tables. The manifest reader supports fresh single-run outputs; do not silently pool repetitions into one run. Keep new results distinct from the historical reference.

## Exact selected settings

`server.sh ENGINE USERS` encodes this table. The user count controls the client concurrency and selects a server configuration; it is **not** a server request cap. Server capacity stays at 128 requests.

| Engine | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Hoid configuration group | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| Hoid NEXTN steps | 3 | 3 | 3 | 2 | 2 | 2 | 1 |
| SGLang NEXTN steps | 3 | 3 | 3 | 2 | 2 | 1 | 0 |
| vLLM MTP tokens | 3 | 3 | 3 | 2 | 2 | 1 | 1 |
| vLLM block rejection + probabilistic draft sampling | yes | yes | yes | yes | yes | yes | yes |
| Patched vLLM MTP tokens | 3 | 3 | 3 | 3 | 3 | not measured | not measured |

Hoid at 2/4 users used the same server group as 1, and 16 used the same group as 8; the selected launcher settings are identical for these pairs. All drafted SGLang cells use `--speculative-use-block-verification`. The three-step cells additionally set `SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE=1`. All SGLang cells use `--hybrid-cache-checkpoints-level 3`, `--cuda-graph-backend-prefill breakable`, `--tp-size 1`, `--enable-metrics`, `--mem-fraction-static 0.85`, `--reasoning-parser auto`, `--tool-call-parser auto`, `--max-running-requests 128`; drafted cells add `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps N --speculative-num-draft-tokens N+1`. The plain SGLang column uses pristine source, without Hoid's draft shortlist or tokenizer cache. Hoid's extra environment and source changes are documented by the root launcher and README.

All vLLM cells use `--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice --language-model-only --enable-prefix-caching --max-model-len 1048576 --max-num-seqs 128 --disable-uvicorn-access-log`. All use MTP speculative configuration with block rejection and probabilistic draft sampling. All cells add `"draft_sample_method":"probabilistic","rejection_sample_method":"block"` to that configuration. Every patched cell uses block rejection and `--additional-config '{"decode_backend":"latency_specialized"}'`.

The client script contains every replay environment flag. It uses `DURATION=1200`, `AIPERF_EXPERIMENTAL_FAST=1`, TP1, one GPU, no max-context override, and no synthetic acceptance. Some selected runs had one error; the generated error table exposes these rather than hiding them.

The vLLM columns are the **best setup we tested**, selected separately per load by maximizing mean P90 interactivity × mean output throughput over tested setups. Repeats of the same setting were averaged for selection; each winning vLLM setting happened to have one run. SGLang is the **best setup we tested**, using 3/2/1 steps at increasing load and no drafts at 64. We tested no CPU pinning, batch-size tuning, or more than three draft tokens. TokenSpeed and TensorRT-LLM were not measured because no public support for this model was available at measurement time.

P90 interactivity uses InferenceX's full-response interactivity metric, calculated before dashboard rounding. Output throughput is total generated tokens divided by elapsed time, per GPU. TTFT is the 90th percentile first-token wait. These are replay metrics, not predictions for arbitrary prompts. Cached prefixes and the conversational workload strongly affect throughput and TTFT.
