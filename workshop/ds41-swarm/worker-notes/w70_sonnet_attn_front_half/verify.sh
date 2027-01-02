#!/bin/bash
# Offline re-verification of the w70 deliverables (CPU + compilers only; never touches /dev/kfd or gpuq).
set -e
W=/srv/dev-bulk/vj-ds41-swarm/w70_sonnet_attn_front_half
R=/srv/dev-bulk/vj-ds41-swarm/repo
K=$R/ops/kernels
cd $W
./build.sh vj_ds41_sol_dual && ./build.sh vj_ds41_sol_csa
cmp out/vj_ds41_sol_dual.hsaco vj_ds41_sol_dual.hsaco && cmp out/vj_ds41_sol_csa.hsaco vj_ds41_sol_csa.hsaco && echo "rebuild is byte-identical to the shipped hsaco"
echo "== CPU oracle: dual lane (3-deep issue) vs tb_row_lane / legacy sol_dual_lane, bitwise"
g++ -std=c++17 -O2 -ffp-contract=off -I $R -I $R/include -I $K -I src -o tests/test_w70_cpu tests/test_w70_cpu.cpp && ./tests/test_w70_cpu
echo "== Emulation proof: DPP lane-0 butterfly == ds_swizzle butterfly (lane 0 / lane 32)"
python3 -I dpp_tree_check.py
for k in sol_dual sol_csa; do
  echo "== strict gate: $k"
  python3 -I $R/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $R/build-gpu vj_ds41_$k.hsaco
  python3 -I $R/tools/vj_strict_gate.py --max-vgpr 40 --audit vj_ds41_$k.hsaco
done
echo "== strict gate with CMake kernarg map + source scan"
python3 -I $R/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $R/build-gpu --kernarg-map $K/vj_ds41_sol.kernargs \
  --src src --src $K/vj_ds41_sol_dot.hiph --src $K/vj_ds41_raw_wob.hiph --src $K/vj_ds41_hc_boundary_fused.hip vj_ds41_sol_dual.hsaco vj_ds41_sol_csa.hsaco
echo "== sibling objects that include vj_ds41_sol_dual.hip (compile + strict gate; not shipped)"
mkdir -p scratch/sib
cp $K/vj_ds41_sol_dual_bf16.hip $K/vj_ds41_sol_dual_chain.hip src/
for n in vj_ds41_sol_dual_bf16 vj_ds41_sol_dual_chain; do
  ./build.sh $n
  python3 -I $R/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $R/build-gpu out/$n.hsaco | tail -2
  mv out/$n.* scratch/sib/
done
rm -f src/vj_ds41_sol_dual_bf16.hip src/vj_ds41_sol_dual_chain.hip
