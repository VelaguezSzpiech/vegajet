#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/scan10.py
nice -n 19 $R/bin/hipcc $F --genco work/scan10.cpp -o $O/scan10.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/scan10.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/scan10.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/scan10.co >work/scan10.gate || true
grep -E 'scan10_|index_plane' work/scan10.gate
export TEST="$(awk '/^vj_q4_scan10_/&&/PASS/{printf "%s ",$1}' work/scan10.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/scan10.cpp -o $O/scan10 -Wl,-rpath,$R/lib
nice -n 19 g++ -O2 -ffp-contract=off -std=c++20 -Isrc work/scan10_cpu.cpp -o $O/scan10_cpu
nice -n 19 $O/scan10_cpu >work/scan10_cpu.log
while ! grep -q '^rc=' work/val10job.log; do sleep 2; done
for m in 8 14 4; do
 log=work/scan10_$m.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/scan10 $m 3 >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$log"
 best=$(awk '/^vj_q4_scan10/ {print $4,$1}' "$log" | sort -n | head -1 | cut -d' ' -f2)
 test -n "$best"
 export TEST="$best"
done
