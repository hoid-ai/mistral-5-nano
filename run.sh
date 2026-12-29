#!/bin/bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
source "$root/settings.sh"
users=${1:-4}
case "$users" in 1|2|4|8|16|32|64) ;; *) echo 'USERS must be 1, 2, 4, 8, 16, 32 or 64' >&2; exit 2;; esac
python3 "$root/engine/check_environment.py"
test -f /data/model/tekken.json || { echo 'Mount the pinned checkpoint read-only at /data/model' >&2; exit 2; }
(cd /opt/engine-build && exec python3 "$root/engine/install.py" launch "$users")
