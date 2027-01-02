#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
python3 - <<'PY'
with open('work/out10.wrap','w') as f,open('work/out10.run','w') as r:
 f.write('#ifdef HOST\n#define OCC10\n#else\n#define OCC10 __attribute__((amdgpu_waves_per_eu(5)))\n#endif\n')
 for pitch in (96,128):
  for w in (8,9,10,12):
   for T in (4,8):
    if pitch==128 and T==8: continue
    for st in range(3 if T==8 else 2):
     name=f'vj_q4_pipe_{pitch}_{w}_{T}_{st}'
     f.write(f'extern "C" __global__ __launch_bounds__({64*w}) OCC10 void {name}(const GemvKA a) {{\n#if defined(HOST)||defined(__HIP_DEVICE_COMPILE__)\npipe_body<{w},{T},{st},{pitch}>(a);\n#endif\n}}\n');r.write(f'if((K==2048)==({pitch}==128)){{ RUN({name},{w}) }}\n')
PY
nice -n 19 $R/bin/hipcc $F --genco work/out10.cpp -o $O/out10.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/out10.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/out10.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/out10.co >work/out10.gate || true
grep -E 'pipe_|out_rows' work/out10.gate
export TEST="$(awk '/^vj_q4_pipe_/&&/PASS/{printf "%s ",$1}' work/out10.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/out10.cpp -o $O/out10 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/out10.cpp -o $O/out10_cpu
nice -n 19 $O/out10_cpu >work/out10_cpu.log
run() {
 local name=work/out10_$1_$2.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/out10 "$1" "$2" > "$name" 2>&1 || { tail -12 "$name";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
all="$TEST"
for k in 1536 2048; do
 export TEST="$all"
 run 30 $k
 best=$(awk '/^vj_q4_pipe_/ {print $4,$1}' work/out10_30_$k.log | sort -n | head -1 | cut -d' ' -f2)
 test -n "$best"
 export TEST="$best"
 run 16 $k
 if [ $k = 1536 ]; then run 30 1280; run 16 1280; fi
 echo "FINISHED $best"
done
