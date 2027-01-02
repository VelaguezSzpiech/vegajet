#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/tmp
mkdir -p fold/{obj,mod}
nice -n19 cmake -S ../src -B gbuild -DVEGAJET_CPU_ONLY=ON
nice -n19 cmake --build gbuild -j2 --target vj_hsaco_gate
cp gbuild/CMakeFiles/vj_hsaco_gate.dir/core/hsaco_gate.cpp.o fold/obj/
nice -n19 g++ -O2 -ffp-contract=off -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I../src -I../src/include fold/probe.cpp fold/obj/hsaco_gate.cpp.o step/joint/obj/grid_planner.cpp.o -L/opt/rocm/lib -lamdhip64 -o fold/probe
cp step/pl2/mod/{vj_kfd_base,vj_ds41_iq1m_lut_iq1s,vj_ds41_iq1m_p2p_sync_m6}.hsaco fold/mod/
cp consume/q1.hsaco fold/mod/vj_ds41_iq1m_lut_q1_0.hsaco
cp fold/{down,pub}.hsaco fold/mod/
for file in fold/mod/*.hsaco; do
 f=$(basename "$file" .hsaco); src=../src/ops/kernels/$f.hip; if [[ $f == down || $f == pub ]]; then src=fold/$f.hip; fi
 python3 ../src/tools/vj_strict_gate.py --max-vgpr 48 --src "$src" "$file"
 gbuild/vj_hsaco_gate "$file"
done
python3 fold/gate.py
(cd fold/mod; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f"|cut -d' ' -f1)" "$(stat -c%s "$f")" "$f";done >SHA256SUMS)
args=("$PWD/fold/mod" "$PWD/lut/experts_l7.bin" "$PWD/../../experts/work/q1lut/experts_l4_q1.bin")
nice -n19 fold/probe --cpu "${args[@]}" | tee fold/cpu.log
python3 -I ../../preflight.py "$PWD/fold/probe" --run "${args[@]}"
