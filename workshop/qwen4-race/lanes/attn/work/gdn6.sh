#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/gdn6gen.py
nice -n 19 $R/bin/hipcc $F --genco work/gdn6.cpp -o $O/replay.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/replay.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/replay.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/replay.co >work/replay.gate || true
grep -E 'replay_|stage_gate' work/replay.gate
nice -n 19 $R/bin/hipcc $F work/gdn6.cpp -o $O/replay -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/gdn6.cpp -o $O/replay_cpu
export TEST="$(awk '/^vj_q4_replay_/&&/PASS/{printf "%s ",$1}' work/replay.gate)"
test -n "$TEST"
nice -n 19 $O/replay_cpu 3 2 >work/replay6_cpu.log
run() {
 local name=work/gdn$1_$2.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/replay "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 12
best=$(awk '/^vj_q4_replay_/ {print $4,$1}' work/gdn30_12.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 16 12
run 30 10
run 16 10
echo "FINISHED $best"
