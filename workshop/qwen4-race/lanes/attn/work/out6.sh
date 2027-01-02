#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
python3 - <<'PY'
with open('work/out6.wrap','w') as f,open('work/out6.run','w') as r:
 for w in (8,9,10,12):
  for s,p in ((0,0),(1,0),(1,1)):
   name=f'vj_q4_lout_{w}_{s}_{p}'
   f.write(f'extern "C" __global__ __launch_bounds__({64*w}) void {name}(const GemvKA a) {{\n#if defined(HOST)||defined(__HIP_DEVICE_COMPILE__)\nlin_out_body<{w},{s},{p}>(a);\n#endif\n}}\n')
   r.write(f'RUN({name},{w})\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/out6.cpp -o $O/out6.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/out6.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/out6.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/out6.co >work/out6.gate || true
grep -E 'lout_|out_rows' work/out6.gate
nice -n 19 $R/bin/hipcc $F work/out6.cpp -o $O/out6 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/out6.cpp -o $O/out6_cpu
export TEST="$(awk '/^vj_q4_lout_/&&/PASS/{printf "%s ",$1}' work/out6.gate)"
test -n "$TEST"
nice -n 19 $O/out6_cpu >work/out6_cpu.log
run() {
 local name=work/out$1_$2.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/out6 "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 1536
best=$(awk '/^vj_q4_lout_/ {print $4,$1}' work/out30_1536.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 16 1536
run 30 1280
run 16 1280
echo "FINISHED $best"
