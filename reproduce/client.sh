#!/usr/bin/env bash
set -euo pipefail
export DATASET_REVISION=${DATASET_REVISION:-23f152f6f0f9399a85901b89a6458def0ef16729}
export AIPERF_RUNTIME_DIR=$(realpath "${BENCH_ROOT:-/opt/benchmark}")
export PYTHONPATH=$AIPERF_RUNTIME_DIR/src PYTHONSAFEPATH=1
ENGINE=${1:?engine}; USERS=${2:?users}; OUTPUT=${3:-/tmp/mistral-replay-$ENGINE-$USERS-$(date +%s)}
case "$ENGINE" in hoid|sglang) FRAMEWORK=sglang;;vllm|vllm-pr77274) FRAMEWORK=vllm;;*) echo "unknown engine" >&2;exit 2;;esac
case "$USERS" in 1|2|4|8|16|32|64);;*) exit 2;;esac
[[ $ENGINE != vllm-pr77274 || $USERS -le 16 ]] || { echo "No measured cell" >&2;exit 2; }
export FRAMEWORK CONC=$USERS RESULT_FILENAME=result
export MTP=1; if [[ $ENGINE == sglang && $USERS == 64 ]];then MTP=0;fi
export HICACHE=0
mkdir -p "$OUTPUT"
export RESULT_DIR=$(realpath "$OUTPUT")
export AGENTIC_OUTPUT_DIR=$RESULT_DIR
export MODEL=${MODEL:-/data/model} MODEL_PREFIX=mistral5nano FRAMEWORK=$FRAMEWORK PRECISION=mxfp4
export EVAL_ONLY=false IS_MULTINODE=false GPU_COUNT=1 TP=1 EP_SIZE=1 RUNNER_TYPE=b300
export KV_OFFLOADING=none SPEC_DECODING=none
if [[ ${HICACHE:-0} == 1 ]]; then
 export KV_OFFLOADING=dram KV_OFFLOAD_BACKEND=hicache KV_OFFLOAD_BACKEND_METADATA='{"name":"hicache"}'
fi
if [[ ${MTP:-0} == 1 ]]; then export SPEC_DECODING=mtp SPEC_ALGORITHM=NEXTN;fi
export PORT=${PORT:-30000} DURATION=1200 AIPERF_EXPERIMENTAL_FAST=1
export AIPERF_SERVER_URL=${AIPERF_SERVER_URL:-http://127.0.0.1:$PORT}
export AIPERF_SERVER_METRICS_URLS=$AIPERF_SERVER_URL/metrics AIPERF_REQUIRED_SERVER_METRIC_PREFIX=$FRAMEWORK:
export AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS=600 AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=false AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING=0
export WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126
unset AIPERF_MAX_CONTEXT_LENGTH AIPERF_EXTRA_INPUTS AIPERF_APPLY_CHAT_TEMPLATE
py=$AIPERF_RUNTIME_DIR/venv/bin/python
curl -fsS "$AIPERF_SERVER_METRICS_URLS" > "$RESULT_DIR/before.prom"
trap 'curl -fsS "$AIPERF_SERVER_METRICS_URLS" > "$RESULT_DIR/after.prom" || true' EXIT
# Require the exact snapshot selected at install time, then run offline.
: "$DATASET_REVISION"
export HF_HOME=${HF_HOME:-$AIPERF_RUNTIME_DIR/hf}
[[ -f "$AIPERF_RUNTIME_DIR/dataset-cache.json" ]] || { echo "Run install-client.sh to materialize and verify the dataset cache" >&2;exit 2; }
[[ $(cat "$AIPERF_RUNTIME_DIR/dataset-revision") == "$DATASET_REVISION" ]] || { echo "Dataset revision differs from installation" >&2;exit 2; }
[[ $(cat "$HF_HOME/hub/datasets--semianalysisai--cc-traces-weka-062126/refs/main") == "$DATASET_REVISION" ]] || { echo "Dataset cache main reference differs" >&2;exit 2; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [[ $FRAMEWORK == sglang ]];then curl -fsS -X POST "$AIPERF_SERVER_URL/flush_cache" >/dev/null;fi
"$py" -m infx.bench agentic
