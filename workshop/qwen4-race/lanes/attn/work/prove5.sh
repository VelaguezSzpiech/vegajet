#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
../kbuild.sh attn vj_q4_attn >work/k5.log
../hbuild.sh attn host5
nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc src/swarm-probe/scores_four.cpp -o $O/scores_cpu
nice -n 19 g++ -O2 -ffp-contract=off -std=c++20 -Isrc work/replay5.cpp -o $O/replay5
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -x hip src/swarm-probe/scores_four.cpp -o $O/scores_four -Wl,-rpath,$R/lib
nice -n 19 $O/scores_cpu >work/cpu5.log
nice -n 19 $O/replay5 /srv/dev-bulk/builds/qwen4-swarm/kvdump 16 >work/replay5.log
for m in 30 16; do
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/scores_four $m >work/forecast5_$m.log 2>&1
 if grep -q 'TIME INVALID' work/forecast5_$m.log; then echo 'TIME INVALID';exit 1;fi
 grep -q '^vj_q4_scores_four' work/forecast5_$m.log
done
echo 'PASS gate, build, CPU, captured and forecast'
