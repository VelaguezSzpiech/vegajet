#!/bin/bash
# b2.sh  round 2: split forms xS, S groups per tile (S x waves x records = 48 = 3072 columns)
set -e
k() { n=$1; shift; ./hs.sh s $n vj_hy41_q8s_row1.hip -DVJ_Q8S_NAME=vj_hy41_q8s_$n -DVJ_Q8S_ONE=1 "$@"; }
k x2 -DVJ_Q8S_SPLIT=2 -DVJ_Q8S_WAVES=8 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_VGPR=64
k x3 -DVJ_Q8S_SPLIT=3 -DVJ_Q8S_WAVES=8 -DVJ_Q8S_FLAT=2
k x4 -DVJ_Q8S_SPLIT=4 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_VGPR=64
k x6 -DVJ_Q8S_SPLIT=6 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=2
