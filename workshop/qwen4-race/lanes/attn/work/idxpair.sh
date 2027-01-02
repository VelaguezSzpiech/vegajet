#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
python3 - <<'PY'
import itertools
with open('work/idxpair.wrap','w') as f,open('work/idxpair.run','w') as d:
 for p,w,c in itertools.product((4,8),(0,1),(0,3)):
    name=f'vj_q4_pair_{p}_{w}_{c}'
    f.write(f'extern "C" __global__ __launch_bounds__({64*p}) void {name}(ProjectKA a) {{project_pair<{p},{w},{c}>(a);}}\n')
    d.write(f'RUN({name},{p})\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/idxpair.cpp -o $O/pair.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/pair.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/pair.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/pair.co >work/pair.gate || true
grep 'pair_' work/pair.gate
nice -n 19 $R/bin/hipcc $F work/idxpair.cpp -o $O/pair -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/idxpair.cpp -o $O/pair_cpu
export TEST="$(awk '/^vj_q4_pair_/&&/PASS/{printf "%s ",$1}' work/pair.gate)"
test -n "$TEST"
nice -n 19 $O/pair_cpu >work/pair_cpu.log
run() {
 local name=work/pair${1}_${2}.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/pair "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 0
best=$(awk '/^vj_q4_pair_/ {print $4,$1}' work/pair30_0.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 30 1
run 16 0
run 16 1
echo "FINISHED $best"
