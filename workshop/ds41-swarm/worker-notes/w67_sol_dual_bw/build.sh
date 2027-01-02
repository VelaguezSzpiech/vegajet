#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
exec 7<../locks/compile_slot0.lock 8<../locks/compile_0.lock 9<../compile_0.lock
flock 7; flock 8; flock 9
nice -n 15 python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/fast_compile_gate.py --json --max-vgpr 40 vj_ds41_sol_dual.hip vj_ds41_sol_dual.hsaco | tee gate.json
/opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn vj_ds41_sol_dual.hsaco > dual.isa
