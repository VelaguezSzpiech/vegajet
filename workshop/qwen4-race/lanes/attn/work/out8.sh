#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
python3 - <<'PY'
with open('work/out8.wrap','w') as f,open('work/out8.run','w') as r:
 f.write('#ifdef HOST\n#define OCC8\n#else\n#define OCC8 __attribute__((amdgpu_waves_per_eu(5)))\n#endif\n')
 import itertools
 for (w,t),sh,m,u in itertools.product(((4,4),(5,4),(6,4),(8,8)),(0,1),(16,32),(1,2)):
    name=f'vj_q4_lo4_{w}_{sh}_{m}_{u}'
    f.write(f'extern "C" __global__ __launch_bounds__({64*w}) OCC8 void {name}(const GemvKA a) {{\n#if defined(HOST)||defined(__HIP_DEVICE_COMPILE__)\nlo4<{w},{t},{sh},{m},{u}>(a);\n#endif\n}}\n');r.write(f'RUN({name},{w},{m})\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/out8.cpp -o $O/out8.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/out8.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/out8.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/out8.co >work/out8.gate || true
grep -E 'lo4_|out_rows' work/out8.gate
export TEST="$(awk '/^vj_q4_lo4_/&&/PASS/{printf "%s ",$1}' work/out8.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/out8.cpp -o $O/out8 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/out8.cpp -o $O/out8_cpu
nice -n 19 $O/out8_cpu >work/out8_cpu.log
run() {
 local name=work/out8_$1_$2.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/out8 "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 1536
best=$(awk '/^vj_q4_lo4_/ {print $4,$1}' work/out8_30_1536.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 16 1536
run 30 1280
run 16 1280
echo "FINISHED $best"
