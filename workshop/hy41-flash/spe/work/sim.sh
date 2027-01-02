#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spe/src
export TMPDIR=/srv/dev-bulk/builds/hy41/s1227b/spe/tmp
export PYTHONPATH=/srv/dev/projects/irongate/sim OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec nice -n15 taskset -c 0-8,12-20 python3 -B -u ../work/sim.py "$@"
