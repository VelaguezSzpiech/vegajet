#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
# Only unmodified numerical source, never the estimate assembly.
nice -n 19 python3 - <<'PY'
from pathlib import Path
w=Path('work')
h=(w/'gdn6.cpp').read_text().split('#ifdef HOST\ntemplate<class F> void compare')[0]
k=(w/'gdn6.inc').read_text(); body=k.split('extern "C" __global__')[0]; selected=[s for s in k.splitlines() if 'void vj_q4_replay_' in s and '_1_1(' in s]
assert len(selected)==2
(w/'screen7_exact.inc').write_text(h.replace('#include "gdn6.inc"',body+'\n'.join(selected)))
PY
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 $R/bin/hipcc $F --genco work/screen7.cpp -o $O/screen7.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/screen7.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/screen7.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/screen7.co >work/screen7.gate
grep -E 'stage_gate|replay_|FAIL' work/screen7.gate
nice -n 19 $R/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 $O/screen7.co | awk '/^[0-9a-f]+ <.*>:/ {p=$2} p ~ /vj_q4_gdn_stage_gate|vj_q4_replay_/ && /v_frexp_/ {print p,$1}' >work/screen7.isa
test "$(grep -c 'v_frexp_exp_i32_f64' work/screen7.isa)" = 3
test "$(grep -c 'v_frexp_mant_f32' work/screen7.isa)" = 3
nice -n 19 $R/bin/hipcc $F work/screen7.cpp -o $O/screen7 -Wl,-rpath,$R/lib -pthread
