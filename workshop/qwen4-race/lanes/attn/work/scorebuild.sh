#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -x hip"
python3 - <<'PY'
with open('work/sc_k.hip','w') as f,open('work/sc_d.inc','w') as d:
 f.write('#include "ops/kernels/q4/vj_q4_attn.hip"\n#include "scores4.inc"\n')
 for h in (2,4):
  for p in (0,1):
   name=f'vj_q4_sc_{h}_{p}'
   f.write(f'extern "C" __global__ __launch_bounds__(256) void {name}(AttnSplitKA ka) {{q4_four_scores<{h},{p}>(ka);}}\n')
   d.write(f'RUN({name},{8//h})\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/sc_k.hip -o $O/sc.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/sc.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/sc.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/sc.co >work/sc.gate || true
grep 'sc_' work/sc.gate
nice -n 19 $R/bin/hipcc $F work/scprobe.cpp -o $O/scprobe -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/scprobe.cpp -o $O/sc_cpu
