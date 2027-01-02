#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/sel10.py
nice -n 19 $R/bin/hipcc $F --genco work/sel10.cpp -o $O/sel10.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/sel10.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/sel10.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/sel10.co >work/sel10.gate || true
grep -E 'vj_q4_sel10_|select_cut' work/sel10.gate
export TEST="$(awk '/^vj_q4_sel10_/&&/PASS/{printf "%s ",$1}' work/sel10.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/sel10.cpp -o $O/sel10 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/sel10.cpp -o $O/sel10_cpu
D=/srv/dev-bulk/builds/qwen4-swarm/kvdump
for m in 9 16 17 30 32; do nice -n 19 $O/sel10_cpu $D $m 0; done >work/sel10_cpu.log
while ! grep -q '^rc=' work/score10bjob.log; do sleep 2; done
for m in 8 14 4; do for l in 0 9; do
 log=work/sel10_${m}_$l.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/sel10 $D $m $l >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$log"
done; done
