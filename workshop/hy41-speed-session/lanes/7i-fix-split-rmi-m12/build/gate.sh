#!/usr/bin/env bash
# Invoke from the lane root after compiling the offline gate tools.
set -euo pipefail
source build/env.sh
export VEGAJET_ROCM_PATH=/opt/rocm
for spec in 'rmi_in4_m12 40 144' 'rmi_val_m12 40 64' 'split_first2_walk4_m12 64 216' 'split_pick2_m12 25 176'; do
    read -r suffix vgpr size <<<"$spec"
    name=vj_hy41_$suffix
    echo "$name=$size" > "$OUT/$name.abi"
    python3 -B tools/vj_strict_gate.py --gate-bin-dir "$OUT" --src ops/kernels/$name.hip --max-vgpr "$vgpr" --max-lds 12288 --kernarg-map "$OUT/$name.abi" --require-abi-set "$OUT/$name.hsaco"
done
python3 -B tools/hy41_hazard_check.py "$OUT"/vj_hy41*.hsaco
python3 -B tools/vj_strict_gate.py --audit "$OUT"/vj_hy41*.hsaco > "$OUT/audit.log"
