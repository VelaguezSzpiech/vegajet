#!/bin/bash
# b1.sh  all arms of round 1. LABEL = ORDER by form: l = loop (two records in flight), fN = flat with N records; gN = waves per group; 1 = single matrix
set -e
S=vj_hy41_q8s_row1.hip; N=vj_hy41_q8s
k() { d=$1; n=$2; shift 2; ./hs.sh $d $n $S -DVJ_Q8S_NAME=${N}_$n "$@"; }
for g in 4 8 16; do k s l$g -DVJ_Q8S_WAVES=$g -DVJ_Q8S_ONE=1; done
k s m8 -DVJ_Q8S_WAVES=8; k s m16 -DVJ_Q8S_WAVES=16
k s f1x3 -DVJ_Q8S_WAVES=1 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1 -DVJ_Q8S_VGPR=64
k s f4x2 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=2 -DVJ_Q8S_ONE=1
k s f8x2 -DVJ_Q8S_WAVES=8 -DVJ_Q8S_FLAT=2 -DVJ_Q8S_ONE=1
k s f16x3 -DVJ_Q8S_WAVES=16 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1 -DVJ_Q8S_VGPR=64
