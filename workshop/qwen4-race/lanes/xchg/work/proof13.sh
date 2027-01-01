#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; export TMPDIR=$O
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 -B - "$O/row.bin" <<'PY'
import sys
exec(open('work/vectors.py').read().split('x.tofile')[0]);x.tofile(sys.argv[1])
PY
nice -n 19 g++ -std=c++20 -ffp-contract=off -O2 -Isrc src/swarm-probe/xchg.cpp -o $O/check13
nice -n 19 $O/check13 $O/row.bin split8
nice -n 19 $O/check13 $O/row.bin shapes
