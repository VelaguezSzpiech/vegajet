#!/bin/bash
# pf.sh DIST TYPE-NAME TYPE OP K : one tile_gemm object with x fetched DIST inputs ahead -> pf1/<name>_p<DIST>.hsaco
n=vj_ds41_tile_$2_k$5; OUT=$PWD/pf1/p$1; mkdir -p $OUT; export OUT
./hc.sh $n ops/kernels/vj_ds41_iq1m_tile_gemm.hip -DVJ_TG_TYPE=$3 -DVJ_TG_OP=$4 -DVJ_TG_K=$5 -DVJ_TG_PF=$1 -DVJ_TG_NAME=$n | sed "s/^/p$1 /"
