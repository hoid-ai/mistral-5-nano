#!/bin/bash
set -euo pipefail
export DATASET_REVISION=${DATASET_REVISION:-23f152f6f0f9399a85901b89a6458def0ef16729}
root=${BENCH_ROOT:-/opt/benchmark}
sha=dc3e0018f4e00657b4359faba7659e379422b0f4
export HF_HOME=${HF_HOME:-$root/hf}
mkdir -p "$root/src"
if [[ ${SKIP_DATA:-0} != 1 ]];then
 [[ ${DATASET_REVISION:-} =~ ^[0-9a-f]{40}$ ]] || { echo "DATASET_REVISION must be a full immutable commit" >&2;exit 2; }
fi
curl -fsSL --retry 4 "https://codeload.github.com/SemiAnalysisAI/InferenceX/tar.gz/$sha" | tar xz -C "$root/src" --strip-components=2 "InferenceX-$sha/inferencex-e2e/infx"
command -v uv || python -m pip install uv
uv venv --allow-existing --python 3.11 "$root/venv"
UV_HTTP_TIMEOUT=120 uv pip install --python "$root/venv/bin/python" --no-config -r "$root/src/infx/bench/agentic/requirements.txt" 'agentx-harness==1.1.3' 'datasets==5.2.0' 'huggingface-hub==1.33.0' 'pyarrow==26.0.1'
if [[ ${SKIP_DATA:-0} != 1 ]];then
 "$root/venv/bin/hf" download --repo-type dataset --revision "$DATASET_REVISION" semianalysisai/cc-traces-weka-062126
 # The measured loader requests main. Resolve that name to our selected cached snapshot offline.
 mkdir -p "$HF_HOME/hub/datasets--semianalysisai--cc-traces-weka-062126/refs"
 printf '%s' "$DATASET_REVISION" > "$HF_HOME/hub/datasets--semianalysisai--cc-traces-weka-062126/refs/main"
 BENCH_ROOT="$root" "$root/venv/bin/python" "$(dirname "$(realpath "$0")")/prepare-dataset.py"
 printf '%s\n' "$DATASET_REVISION" > "$root/dataset-revision"
fi
