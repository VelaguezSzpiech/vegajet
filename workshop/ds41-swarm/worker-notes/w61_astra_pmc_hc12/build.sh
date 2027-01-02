#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
export TMPDIR=$PWD
exec 9<../locks/compile_slot0.lock
flock 9
../fast_lab/compile_hsaco.sh "$PWD/$1.hip" "$PWD/$1.hsaco" --max-vgpr 40 -- -DVJ_VERIFY_PMC -DVJ_VERIFY_M12 -mllvm -disable-machine-licm 2>&1 | tee "$1.log"
