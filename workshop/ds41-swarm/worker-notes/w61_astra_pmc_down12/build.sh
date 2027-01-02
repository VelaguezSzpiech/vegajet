#!/bin/bash
set -eu
export VJ_ALLOW_GPU=0
cd /srv/dev-bulk/vj-ds41-swarm/w61_astra_pmc_down12
export TMPDIR=$PWD
for name in "$@"; do
 src=$PWD/$name.hip
 if [[ $name == base ]]; then src=$PWD/../repo/ops/kernels/vj_ds41_verify_down_v5.hip; fi
 (flock 9; ../fast_lab/compile_hsaco.sh "$src" "$PWD/$name.hsaco" --max-vgpr 40 -- -DVJ_VERIFY_PMC -DVJ_VERIFY_M12 -mllvm -disable-machine-licm) 9<../locks/compile_0.lock > "$name.log" 2>&1 || { tail -25 "$name.log"; exit 1; }
 tail -10 "$name.log"
 /srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump -d "$name.hsaco" > "$name.isa"
 grep 'v_mul_lo_u32' "$name.isa" || :
done
