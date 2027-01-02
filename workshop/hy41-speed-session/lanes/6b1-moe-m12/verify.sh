#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export TMPDIR="$PWD/build"
k=vj_hy41_rows_list_m12
llvm=/opt/rocm/llvm/bin
HIP_PLATFORM=amd hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm \
    -std=c++20 -Isource source/ops/kernels/$k.hip -o build/$k.bundle
"$llvm/clang-offload-bundler" --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input=build/$k.bundle --output=build/$k.hsaco
"$llvm/llvm-objdump" -h -d build/$k.hsaco > build/disasm.txt
"$llvm/llvm-readelf" -n build/$k.hsaco > build/metadata.txt
python3 -B - <<'PY'
import re
from pathlib import Path
m=Path('build/metadata.txt').read_text()
d=Path('build/disasm.txt').read_text()
assert 'amdgcn-amd-amdhsa--gfx906' in m and 'elf64-amdgpu' in d
def field(name):return int(re.search(r'\.'+name+r':\s+(\d+)',m)[1])
for name,expected in [('sgpr_spill_count',0),('vgpr_spill_count',0),('private_segment_fixed_size',0),('max_flat_workgroup_size',192),('wavefront_size',64),('kernarg_segment_size',32)]:
    assert field(name)==expected,name
text=int(re.search(r'\.text\s+([0-9a-f]+)\s+',d)[1],16)
assert text<24576 and field('vgpr_count')<=40 and field('group_segment_fixed_size')<=4096
assert not re.search(r'\bscratch_|\bbuffer_load[^\n]*\blds\b|\bv_(?:read|write)lane_',d)
print('PASS gfx906: text',text,'VGPR',field('vgpr_count'),'SGPR',field('sgpr_count'),'LDS',field('group_segment_fixed_size'),'no spills')
PY
for test in test_hy41_rows_list_m12 test_hy41_rows_list; do
    g++ -std=c++20 -O3 -DHY41_EMU -Isource source/tests/$test.cpp -o build/$test
    build/$test | tee build/$test.txt
done
g++ -std=c++20 -O2 -DHY41_EMU -Isource -fsanitize=undefined -fno-sanitize-recover=all \
    source/tests/test_hy41_rows_list_m12.cpp -o build/ubsan
build/ubsan | tee build/ubsan.txt
sha256sum build/$k.hsaco
