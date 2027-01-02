#!/bin/bash
set -eu
B=/srv/dev-bulk/builds/hy41/math/pool
OPENBLAS_NUM_THREADS=1 nice -n19 ionice -c3 python3 -B pool_real.py $B
cd ../src
TMPDIR=$B g++ -std=c++20 -O1 -march=native -ffp-contract=off -DHY41_EMU -w -I. tests/test_hy41_pool4.cpp -o $B/real
cd $B; ulimit -c 0
rc=0
for l in 0 1 5 9 13 17 21 25 29 33 37 41; do echo layer=$l; ./real real$l.bin weights$l.bin || rc=1; done
exit $rc
