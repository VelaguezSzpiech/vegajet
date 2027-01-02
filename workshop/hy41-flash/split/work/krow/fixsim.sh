#!/bin/bash
# fixsim.sh   vj_hy41_rkt_close: as run in krow1, with the late store data the hardware allows (store and next instruction swapped), and with s_nop; then all kernels of the new module at 2, 3, 4 rows
cd /srv/dev-bulk/builds/hy41/split9/krow; P=../wk/tools/hy41_rows_trips_sim.py; O=../engk/mod
for m in $O ../fix/late ../fix; do echo "== $m"; timeout 500 python3 -B $P d4.txt $O $m/vj_hy41_rkt.hsaco 2 hc_site; done
for k in 2 3 4; do echo "== new, $k rows"; timeout 1500 python3 -B $P d$k.txt $O ../fix/vj_hy41_rkt.hsaco 4; done
for k in 2 4; do echo "== new, $k rows, a cell missing"; HY41_LOST=lost timeout 900 python3 -B $P d$k.txt $O ../fix/vj_hy41_rkt.hsaco 3; done
