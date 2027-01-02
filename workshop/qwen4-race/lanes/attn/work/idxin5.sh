#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -x hip"
python3 - <<'PY'
import itertools
with open('work/idxin5.wrap','w') as f,open('work/idxin5.run','w') as d:
 for p,w,c in itertools.product((0,1),(0,1),(0,3)):
    name=f'vj_q4_project_{p}_{w}_{c}'
    f.write(f'extern "C" __global__ __launch_bounds__(512) void {name}(ProjectKA a) {{project_index<{p},{w},{c}>(a);}}\n')
    d.write(f'RUN({name})\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/idxin5.cpp -o $O/project.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/project.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/project.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/project.co >work/project.gate || true
grep 'project_' work/project.gate
nice -n 19 $R/bin/hipcc $F work/idxin5.cpp -o $O/project -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/idxin5.cpp -o $O/project_cpu
