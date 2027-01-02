#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/score10b.py
nice -n 19 $R/bin/hipcc $F --genco work/score10b.cpp -o $O/score10b.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/score10b.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/score10b.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/score10b.co >work/score10b.gate || true
grep -E 'vj_q4_s10b_|scores_four' work/score10b.gate
export TEST="$(awk '/^vj_q4_s10b_/&&/PASS/{printf "%s ",$1}' work/score10b.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/score10b.cpp -o $O/score10b -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/score10b.cpp -o $O/score10b_cpu
nice -n 19 $O/score10b_cpu >work/score10b_cpu.log
while ! grep -q '^rc=' work/score10job.log; do sleep 2; done
run(){
 log=work/score10b_${1}_$Z.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/score10b $1 >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$log"
}
export Z=16
run 30
best=$(awk '/^vj_q4_s10b_/ {print $4,$1}' "$log" | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 16
for Z in 8 24 32; do run 30; done
