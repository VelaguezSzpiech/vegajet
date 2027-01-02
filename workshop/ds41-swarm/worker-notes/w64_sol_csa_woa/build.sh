#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1 MAKEFLAGS=-j2
for name in vj_ds41_sol_csa vj_ds41_sol_csa_fast; do
    bash ../bin/flock_wrap.sh ../fast_lab/compile_hsaco.sh "$name.hip" "$PWD/$name.hsaco" --max-vgpr 40 \
        --kernarg-map vj64.kernargs -- -mllvm -amdgpu-atomic-optimizer-strategy=None
done
python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16384 --kernarg-map vj64.kernargs \
    --src csa64.hiph --src vj_ds41_sol_csa_woa.hip vj_ds41_sol_csa.hsaco vj_ds41_sol_csa_fast.hsaco
