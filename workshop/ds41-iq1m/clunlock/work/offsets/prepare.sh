#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp
mkdir -p offsets/{obj,mod}
nice -n19 cmake -S ../src -B gbuild -DVEGAJET_CPU_ONLY=ON
nice -n19 cmake --build gbuild -j2 --target vj_hsaco_gate
cp gbuild/CMakeFiles/vj_hsaco_gate.dir/core/hsaco_gate.cpp.o offsets/obj/
python3 - <<'PY'
from pathlib import Path
s=Path('fold/probe.cpp').read_text();Path('offsets/memory.inc').write_text(s[s.index('#define CK'):s.index('int main(')])
PY
nice -n19 g++ -O2 -mfma -ffp-contract=off -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I../src -I../src/include offsets/probe.cpp offsets/obj/hsaco_gate.cpp.o step/joint/obj/grid_planner.cpp.o -L/opt/rocm/lib -lamdhip64 -o offsets/probe
cp ../../clmega/work/mod/m6/{vj_kfd_base,vj_ds41_iq1m_down_m6_f32_iq1s}.hsaco offsets/mod/
cp offsets/down.hsaco offsets/mod/vj_ds41_iq1m_down_offsets_iq1s.hsaco
for file in offsets/mod/*.hsaco; do
 f=$(basename "$file" .hsaco); src=../src/ops/kernels/$f.hip; if [[ $f == *offsets* ]]; then src=offsets/down.hip; elif [[ $f == *down_m6* ]]; then src=../src/ops/kernels/vj_ds41_iq1m_down6_iq1s.hip; fi
 python3 ../src/tools/vj_strict_gate.py --max-vgpr 40 --src "$src" "$file"
 gbuild/vj_hsaco_gate "$file"
done
python3 offsets/gate.py
(cd offsets/mod; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f"|cut -d' ' -f1)" "$(stat -c%s "$f")" "$f";done >SHA256SUMS)
args=("$PWD/offsets/mod" "$PWD/lut/experts_l7.bin")
nice -n19 offsets/probe --cpu "${args[@]}" | tee offsets/cpu.log
python3 -I ../../preflight.py "$PWD/offsets/probe" --run "${args[@]}"
