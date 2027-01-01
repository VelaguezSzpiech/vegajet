#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/score10.py
nice -n 19 $R/bin/hipcc $F --genco work/score10.cpp -o $O/score10.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/score10.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/score10.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/score10.co >work/score10.gate || true
grep -E 'vj_q4_s10_|scores_four' work/score10.gate
export TEST="$(awk '/^vj_q4_s10_/&&/PASS/{printf "%s ",$1}' work/score10.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/score10.cpp -o $O/score10 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/score10.cpp -o $O/score10_cpu
nice -n 19 $O/score10_cpu >work/score10_cpu.log
while ! grep -q '^rc=' work/scan10job.log; do sleep 2; done
run(){
 log=work/score10_${1}_$Z.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/score10 $1 >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$log"
}
export Z=16
run 30
best=$(awk '/^vj_q4_s10_/ {print $4,$1}' "$log" | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 16
for Z in 8 24 32; do run 30; done
