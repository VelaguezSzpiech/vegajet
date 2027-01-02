#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="${R:-/srv/dev-bulk/builds/m5n/release}"
export VJ_ALLOW_GPU=0
export TMPDIR="$HERE/tmp"

if [[ ! -x "$HERE/cpu_oracle" || "${1:-}" == "--build" ]]; then
    "$HERE/build_solo_tests.sh" --probes-only
fi

mkdir -p "$HERE/logs"
"$HERE/cpu_oracle" "$R/work" | tee "$HERE/logs/cpu_oracle.log"
