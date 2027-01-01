#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/val10.py
nice -n 19 $R/bin/hipcc $F --genco work/val10.cpp -o $O/val10.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/val10.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/val10.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/val10.co >work/val10.gate || true
grep -E 'laneval|fixed_values' work/val10.gate
export TEST="$(awk '/^vj_q4_(laneval|fixed_values)/&&/PASS/{printf "%s ",$1}' work/val10.gate)"
test -n "$TEST"
nice -n 19 $R/bin/hipcc $F work/val10.cpp -o $O/val10 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/val10.cpp -o $O/val10_cpu
nice -n 19 $O/val10_cpu >work/val10_cpu.log
for m in 30 16; do
 log=work/val10_$m.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/val10 $m 118088 >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$log"
 best=$(awk '/^vj_q4_laneval/ {print $4,$1}' "$log" | sort -n | head -1 | cut -d' ' -f2)
 test -n "$best"
 export TEST="vj_q4_fixed_values $best"
done
