#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
exec 8<../locks/compile_1.lock 9<../compile_1.lock
flock 8; flock 9
k=vj_ds41_raw_k7
nice -n 15 python3 ../fast_lab/fast_compile_gate.py "$k.hip" "$k.hsaco" --json --max-vgpr 40 --no-auto-pch -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1 --abi-header ../repo/ops/kernels/vj_ds41_k7_v3.hpp > gate.json || { grep -A4 errors gate.json; exit 1; }
/srv/dev/opt/therock-7.12/llvm/bin/llvm-objdump -d "$k.hsaco" > candidate.isa
python3 -c 'import json;print(*[(k["name"],k["vgpr"],k["text"],k["hazards"],k["vmem_x4"],k["vmcnt0_waits"]) for k in json.load(open("gate.json"))["kernels"]])'
