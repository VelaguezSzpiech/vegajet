#!/bin/bash
set -eu
for a in d1 rod1 dp1 rodp1 d2 dp2; do
 flags=(-DVJ_HY_IQ2_DICT -DVJ_HY_FMT=22 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_AHEAD=${a: -1})
 [[ $a == ro* ]] && flags+=(-DVJ_HY_READONLY)
 [[ $a == *p* ]] && flags+=(-DVJ_HY_PLANES)
 echo $a
 ../../light.sh ./hs.sh $a gu22 vj_hy41_exp_row1.hip "${flags[@]}"
done
