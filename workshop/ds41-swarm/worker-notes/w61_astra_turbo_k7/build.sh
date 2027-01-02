#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
exec 7<../locks/compile_slot0.lock 8<../locks/compile_0.lock 9<../compile_0.lock
flock 7; flock 8; flock 9
/srv/dev-bulk/vj-ds41-swarm/fast_lab/compile_hsaco.sh "$1.hip" "$PWD/$1.hsaco" --max-vgpr 40 -- -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1 2>&1 | tee "$1.log"
size -A "$1.hsaco" | grep .text
