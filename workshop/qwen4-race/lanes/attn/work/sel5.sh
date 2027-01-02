#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
D=/srv/dev-bulk/builds/qwen4-swarm/kvdump
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -x hip"
nice -n 19 python3 work/sel5.py
nice -n 19 $R/bin/hipcc $F --genco work/select5.cpp -o $O/select5.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/select5.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/select5.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/select5.co >work/sel5.gate || true
grep 'sel_' work/sel5.gate
nice -n 19 $R/bin/hipcc $F work/select5.cpp -o $O/select5 -Wl,-rpath,$R/lib
nice -n 19 g++ -DHOST -march=native -O2 -ffp-contract=off -std=c++20 -Isrc work/select5.cpp -o $O/select5_cpu
for m in 9 16 17 30 32; do nice -n 19 $O/select5_cpu $D $m 0; done >work/sel5_cpu.log
for m in 8 14; do for l in 0 9; do
 log=work/sel5_${m}_${l}.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/select5 $D $m $l >$log 2>&1
 if grep -q 'TIME INVALID' $log; then echo 'TIME INVALID';exit 1;fi
 grep '^vj' $log
done;done
