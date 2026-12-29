# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
#!/bin/bash
set -eu
export PYTHONPATH=${SGLANG_SRC:-/opt/pin}/python PYTHONUNBUFFERED=1 SGLANG_PLUGINS=forward_hot_reload SGLANG_FORWARD_HOT_RELOAD=1
export PREFILL=breakable
steps=${STEPS:-3}; args=()
if (( steps > 0 )); then args+=(--speculative-algorithm NEXTN --speculative-num-steps "$steps" --speculative-eagle-topk 1 --speculative-num-draft-tokens "$((steps+1))"); fi
if [[ ${CACHE_REPORT:-0} = 1 ]];then args+=(--enable-cache-report);fi
exec python engine.py --model-path /data/model --served-model-name /data/model --host 127.0.0.1 --port 30000 --tp-size 1 --enable-metrics --mem-fraction-static 0.85 --reasoning-parser auto --tool-call-parser auto --max-running-requests 128 "${args[@]}" --cuda-graph-backend-prefill "$PREFILL" "$@"
