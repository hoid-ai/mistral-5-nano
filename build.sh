#!/bin/bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
python3 "$root/engine/check_environment.py" --packages-only
python3 -m pip install --no-deps -e /opt/pin/examples/plugins/forward_hot_reload
export PYTHONPATH=/opt/pin/python SGLANG_RUST_BUILD_MODE=force
python3 -c 'from sglang.srt.mem_cache.rust_tree_core.extension import bindings; print(bindings.__file__)'
mkdir -p /opt/engine-build
(cd /opt/engine-build && python3 "$root/engine/install.py" build /opt/pin && python3 "$root/engine/install.py" verify)
