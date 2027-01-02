#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
export VJ_ALLOW_GPU=0
export LD_LIBRARY_PATH="/srv/dev/opt/therock-7.12/lib"
export TMPDIR="$HERE/tmp"
mkdir -p "$TMPDIR"
ulimit -c 0

tag="$1"; shift
log="$HERE/sim-${tag}.log"
json="$HERE/sim-${tag}.json"
SUMMARY="$json" nice -n 16 /srv/dev/projects/irongate/sim/forecast \
  "$HERE/s4score_bench" --mode sim "$@" >"$log" 2>&1
grep -E "PROOF|SIM_PARITY|FORECAST|PASS" "$log" | tail -n 20
