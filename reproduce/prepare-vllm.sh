#!/usr/bin/env bash
set -euo pipefail
# Run inside the pinned vLLM image, with an empty writable destination.
ROOT=$(realpath "$(dirname "$0")")
DEST=${1:?destination for patched Python package}
mkdir -p "$DEST"
[[ ! -e $DEST/vllm ]] || { echo 'destination already contains vllm' >&2;exit 1; }
cp -r "$(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')" "$DEST/vllm"
patch -p1 -d "$DEST" < "$ROOT/vllm-pr77274.patch"
printf 'Set VLLM_PATCHED_ROOT=%s for patched runs.\n' "$(realpath "$DEST")"
