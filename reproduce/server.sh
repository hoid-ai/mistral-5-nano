#!/usr/bin/env bash
set -euo pipefail
ROOT=$(realpath "$(dirname "$0")/..")
ENGINE=${1:?usage: server.sh ENGINE USERS}; USERS=${2:?users}
case "$USERS" in 1|2|4|8|16|32|64);; *) echo 'users must be 1,2,4,8,16,32,64' >&2; exit 2;; esac
# Always start a fresh process for a new cell.
case "$ENGINE" in
 hoid) exec bash "$ROOT/run.sh" "$USERS";;
 sglang)
  # The baseline must not inherit another launcher's draft or cache tuning.
  unset SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE SGLANG_TEKKEN_RENDER SGLANG_TEKKEN_CACHE_MB SGLANG_TEKKEN_SPANS
  unset M5_DRAFT_TEK M5_STATIC M5_PREFIX M5_DRAFT_PREFIX M5_DRAFT_MAX_ASCII M5_GROUP_VERIFY M5_MTP AX_GDP AX_PTX CACHE_REPORT
  python3 "$ROOT/engine/check_environment.py"
  python3 - "$ROOT/engine" <<'CHECK'
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import install
install.require(install.tree(Path('/opt/pin')) == install.BASE,
                'Unexpected SGLang source tree; require pristine pinned build')
CHECK
  case "$USERS" in 1|2|4) STEPS=3;export SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE=1;; 8|16) STEPS=2;;32) STEPS=1;;64) STEPS=0;;esac
  export STEPS SGLANG_SRC=/opt/pin
  args=(--hybrid-cache-checkpoints-level 3)
  if ((STEPS));then args+=(--speculative-use-block-verification);fi
  (cd "$ROOT/engine" && exec bash serve2.sh "${args[@]}");;
 vllm|vllm-pr77274)
  # Only the patched branch below may select the copied Python package.
  unset PYTHONPATH
  export PYTHONUNBUFFERED=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=600
  case "$USERS" in 1|2|4) drafts=3;;8|16) drafts=2;;32|64) drafts=1;;esac
  fields=''
  if [[ $ENGINE == vllm-pr77274 ]];then
   if (( USERS>16 ));then echo 'No patched vLLM cell measured at 32 or 64 users' >&2;exit 2;fi
   drafts=3
   export PYTHONPATH=${VLLM_PATCHED_ROOT:?run prepare-vllm.sh first and set VLLM_PATCHED_ROOT}
  fi
  fields=',"draft_sample_method":"probabilistic","rejection_sample_method":"block"'
  args=()
  if [[ $ENGINE == vllm-pr77274 ]];then args+=(--additional-config '{"decode_backend":"latency_specialized"}');fi
  exec vllm serve /data/model --served-model-name /data/model --host 127.0.0.1 --port 30000 --tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice --language-model-only --enable-prefix-caching --max-model-len 1048576 --max-num-seqs 128 --disable-uvicorn-access-log --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$drafts$fields}" "${args[@]}";;
 *) echo 'engine must be hoid, sglang, vllm, vllm-pr77274' >&2;exit 2;;
esac
