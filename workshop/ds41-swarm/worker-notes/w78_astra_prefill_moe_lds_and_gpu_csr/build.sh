#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
T=/srv/dev/opt/therock-7.12
R=$PWD/../repo
export PATH=$T/llvm/bin:/opt/rocm/llvm/bin:$PATH
mkdir -p tmp hsaco
exec 9<../locks/compile_0.lock
flock 9
n=vj_prefill_moe_q3_turbo
nice -n15 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Iwork/ops/kernels -Iwork -mllvm -disable-machine-licm -o tmp/$n.bundle work/ops/kernels/$n.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=hsaco/$n.hsaco --unbundle
llvm-objdump -d --mcpu=gfx906 hsaco/$n.hsaco > tmp/$n.s
llvm-readelf -n hsaco/$n.hsaco > tmp/$n.notes
size -A hsaco/$n.hsaco | grep .text
# Build the manifest gate from the patched checkout's actual CMake generator.
python3 - <<'PY'
from pathlib import Path
s=Path('work/CMakeLists.txt').read_text()
g=s[s.index('set(VJ_GATE_MANIFEST'):s.index('add_library(vegajet_core')]
Path('tmp/table.cmake').write_text('cmake_minimum_required(VERSION 3.20)\n'+g.replace('${CMAKE_CURRENT_SOURCE_DIR}',str(Path('work').resolve())))
Path('tmp/kernarg.json').write_text('{"*":24}')
PY
(cd tmp && cmake -P table.cmake)
nice -n15 g++ -std=c++17 -O2 -pthread -Itmp/generated -Iwork -Iwork/include $R/tools/hsaco_gate_main.cpp work/core/{hsaco_gate,grid_planner}.cpp -o tmp/vj_hsaco_gate
cp $R/build-gpu/vj_isa_scan tmp/
python3 -I $R/tools/vj_strict_gate.py --max-vgpr 64 --max-lds 24576 --kernarg-map tmp/kernarg.json --gate-bin-dir tmp --src work/ops/kernels/$n.hip --src work/ops/kernels/vj_prefill_moe_q3_grouped.hip hsaco/$n.hsaco | tee $n.gate
