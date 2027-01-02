#!/bin/bash
# both arms in the simulator: shape 10 (ov1 product, 96 rows), 7 (token-major) and 2 (rows not a multiple of 128) at 32 and 96 rows
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/pq2; : > $W/gemm2-sim.log
for c in "2 32" "10 96" "7 32"; do set -- $c; $W/../../sim.sh timeout 1200 env VJ_ALLOW_GPU=1 SUMMARY=$W/gemm2-sim-$1.json /srv/dev/projects/irongate/sim/forecast $O/gemm2_probe $O/mod $2 --only $1 >> $W/gemm2-sim.log 2>&1; echo "shape $1 rows $2 rc=$?" >> $W/gemm2-sim.log; done; echo ALL DONE >> $W/gemm2-sim.log
