#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
D=/srv/dev-bulk/builds/qwen4-swarm/kvdump
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
../kbuild.sh attn vj_q4_attn >work/k6.log
grep -E 'local_project|select_cut' work/k6.log
BENCH=$PWD/work/bench6.cpp ../hbuild.sh attn host6
for p in index_local select_cut; do
 nice -n 19 g++ -DHOST -march=native -O2 -ffp-contract=off -std=c++20 -Isrc src/swarm-probe/$p.cpp -o $O/${p}_cpu
 nice -n 19 $R/bin/hipcc $F src/swarm-probe/$p.cpp -o $O/$p -Wl,-rpath,$R/lib
done
nice -n 19 g++ -O2 -ffp-contract=off -std=c++20 -Isrc work/bundle_cpu.cpp -o $O/bundle_cpu
nice -n 19 $O/bundle_cpu >work/bundle6.log
nice -n 19 $O/index_local_cpu >work/project6_cpu.log
for m in 9 16 17 30 32; do nice -n 19 $O/select_cut_cpu $D $m 0; done >work/select6_cpu.log
echo 'PASS gate, host, CPU for local projection, selector, independent switches'
sim() {
 local name=work/f6_$1.log; shift
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast "$@" >$name 2>&1
 if grep -q 'TIME INVALID' $name; then echo 'TIME INVALID';exit 1;fi
 grep '^vj' $name
}
for M in 30 16; do for card in 0 1; do sim p${M}_$card $O/index_local $M $card; done; done
for M in 4 8 14; do for l in 0 9; do sim s${M}_$l $O/select_cut $D $M $l; done; done
