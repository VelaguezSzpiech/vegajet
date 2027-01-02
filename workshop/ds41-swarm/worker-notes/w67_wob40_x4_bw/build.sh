#!/bin/bash
set -eu
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
exec 9>/tmp/vj-compile-2.lock
flock 9
nice -n 15 python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/fast_compile_gate.py --json --max-vgpr 40 vj_ds41_raw_wob_mega.hip vj_ds41_raw_wob_mega.hsaco > gate.json || { head -25 gate.json; exit 1; }
head -12 gate.json
/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 vj_ds41_raw_wob_mega.hsaco > candidate.s
rg -n 'buffer_load_dwordx4|v_mul_lo_u32|s_bfe_i64' candidate.s
