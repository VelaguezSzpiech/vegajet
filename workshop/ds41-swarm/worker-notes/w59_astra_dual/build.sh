#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
exec 7<../locks/compile_slot0.lock 8<../locks/compile_0.lock 9<../compile_0.lock
flock 7; flock 8; flock 9
for k in "$@"; do
 nice -n 15 /srv/dev-bulk/vj-ds41-swarm/fast_lab/compile_hsaco.sh "$PWD/$k.hip" "$PWD/$k.hsaco" --max-vgpr 40 2>&1 | tee "$k.log"
 /opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn "$k.hsaco" > "$k.isa"
done
