#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
D=/srv/dev-bulk/builds/qwen4-swarm/kvdump
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Iwork/next -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 python3 work/gen_next.py
nice -n 19 $R/bin/hipcc $F --genco work/next/ops/kernels/q4/vj_q4_attn.hip -o $O/next.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/next.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/next.co
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/next.co >work/next.gate
grep -E 'local_project|select_cut' work/next.gate
nice -n 19 g++ -O2 -std=c++20 -Iwork/next -Isrc -I$R/include -fsyntax-only work/bench5.cpp
for p in project select; do
 nice -n 19 g++ -DHOST -march=native -O2 -ffp-contract=off -std=c++20 -Iwork/next -Isrc work/next_$p.cpp -o $O/next_${p}_cpu
 nice -n 19 $R/bin/hipcc $F work/next_$p.cpp -o $O/next_$p -Wl,-rpath,$R/lib
done
nice -n 19 $O/next_project_cpu >work/next_project_cpu.log
for m in 9 16 17 30 32; do nice -n 19 $O/next_select_cpu $D $m 0; done >work/next_select_cpu.log
sim() {
 local name=work/next_$1.log; shift
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast "$@" >$name 2>&1
 if grep -q 'TIME INVALID' $name; then echo 'TIME INVALID';exit 1;fi
 grep '^vj' $name
}
for M in 30 16; do for card in 0 1; do sim p${M}_$card $O/next_project $M $card; done; done
for M in 4 8 14; do for l in 0 9; do sim s${M}_$l $O/next_select $D $M $l; done; done
