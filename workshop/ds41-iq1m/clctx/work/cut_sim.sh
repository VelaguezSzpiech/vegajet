#!/bin/bash
# the split selection with the real kernels in the simulator: N KIND ROWS BLOCKS LOST
cd "$(dirname "$0")"; for a in "98304 1 2 1 0" "131072 0 6 0 0" "98311 2 3 0 0" "98310 4 1 1 0" "98304 1 2 1 1" "98304 1 2 1 2"; do set -- $a
SUMMARY=$PWD/sim/cut_$1_$2_$3_$4_$5.json nice taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast tmp/cutp mod/u1 mod/u3 $a 2>&1 | cut -c1-140; done
