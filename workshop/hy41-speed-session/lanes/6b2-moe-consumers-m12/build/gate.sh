#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../source"
export TMPDIR=$(realpath ../build)
b=$TMPDIR
python3 -B - <<'PY'
import difflib, pathlib
p=pathlib.Path('ops/kernels/hsaco_gates.txt')
b=pathlib.Path('../build')
old=new=p.read_text()
ka=[]
for base,formats,anchor,n in [('gu_s64',('16','18','21','22','22_18','23'),'vj_hy41_gu_s64_rows_22_18_o stream\n',96),('down_rt',('18','21','23'),'vj_hy41_down_rt_18 tiled\n',72)]:
    names=[f'vj_hy41_{base}_m12_{f}' for f in formats]
    assert new.count(anchor)==1
    new=new.replace(anchor,anchor+''.join(a+' stream\n' for a in names))
    ka.extend(f'{a}={n}\n' for a in names)
(b/'manifest.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+str(p),'b/'+str(p))))
(b/'kernargs').write_text(''.join(ka))
(b/p).parent.mkdir(parents=True,exist_ok=True)
(b/p).write_text(new)
cm=pathlib.Path('CMakeLists.txt').read_text()
block=cm[cm.index('set(VJ_GATE_MANIFEST '):cm.index('file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/hsaco_gates.inc"')]
block=block.replace('set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${VJ_GATE_MANIFEST}")','')
(b/'manifest.cmake').write_text('cmake_minimum_required(VERSION 3.20)\n'+block+'file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/hsaco_gates.inc" CONTENT "${VJ_GATE_INC}" @ONLY)\n')
PY
git apply --check "$b/manifest.patch"
(cd "$b"; cmake -P manifest.cmake)
g++ -std=c++20 -O2 -I. -Iinclude -I"$b/generated" tools/hsaco_gate_main.cpp core/hsaco_gate.cpp core/grid_planner.cpp -pthread -o "$b/vj_hsaco_gate"
g++ -std=c++20 -O2 -I. -Iinclude tools/vj_isa_scan_main.cpp core/hsaco_isa_scan.cpp -pthread -o "$b/vj_isa_scan"
files=(../build/vj_hy41_*_m12_*.hsaco)
"$b/vj_hsaco_gate" "${files[@]}" | tee "$b/manifest.log"
python3 -B tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --gate-bin-dir "$b" --require-abi-set --kernarg-map "$b/kernargs" --src ops/kernels/vj_hy41_gu_s64_m12.hip --src ops/kernels/vj_hy41_down_rt_m12.hip --src ops/kernels/vj_hy41_m12_routes.hiph "${files[@]}" | tee "$b/strict.log"
for c in hazard barrier; do python3 -B tools/hy41_${c}_check.py "${files[@]}" | tee "$b/$c.log"; done
(cd "$b"; sha256sum vj_hy41_*_m12_*.hsaco > SHA256SUMS)
