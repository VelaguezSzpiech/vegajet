#!/bin/bash
set -eu
export TMPDIR=$PWD/build HOME=$PWD/build VEGAJET_ROCM_PATH=/opt/rocm
python3 -B - <<'PY'
seen=set()
with open('build/hsaco_gates.inc','w') as f:
 for line in open('source/ops/kernels/hsaco_gates.txt'):
  x=line.split('#')[0].split()
  if not x:continue
  assert x[0] not in seen; seen.add(x[0])
  print('    {"%s", KernelClass::%s, %su},'%(x[0],x[1].title(),x[2] if len(x)>2 else 0),file=f)
PY
if [[ ! -x build/vj_hsaco_gate ]]; then
 nice -n15 g++ -std=c++20 -O2 -Ibuild -Isource -Isource/include -pthread source/tools/hsaco_gate_main.cpp source/core/{hsaco_gate,grid_planner}.cpp -o build/vj_hsaco_gate
 nice -n15 g++ -std=c++20 -O2 -Ibuild -Isource -Isource/include -pthread source/tools/vj_isa_scan_main.cpp source/core/hsaco_isa_scan.cpp -o build/vj_isa_scan
fi
printf '%s\n' 'vj_hy41_rmi_in4_m12 144' 'vj_hy41_rmi_val_m12 64' 'vj_hy41_split_first2_walk4_m12 216' 'vj_hy41_split_pick2_m12 176' >build/args.map
src=()
for f in source/ops/kernels/vj_hy41_{split_pick2,split_first2_walk4,rmi_in4,rmi_val}_m12.hip source/ops/kernels/vj_hy41_rmi_m12.hiph; do src+=(--src "$f"); done
python3 -B source/tools/vj_strict_gate.py --gate-bin-dir $PWD/build --max-vgpr 64 --max-lds 12288 --kernarg-map build/args.map --require-abi-set "${src[@]}" build/*_m12.hsaco
