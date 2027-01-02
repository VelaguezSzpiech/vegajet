#!/bin/bash
# sets.sh OUTDIR "FMTS" FLAGS... : vj_hy41_down_sets for these formats
o=$1; f=$2; shift 2; export KN=vj_hy41_down_sets KSRC=ops/kernels/vj_hy41_down_sets.hip
for x in $f; do ../../../light.sh $PWD/hs.sh $o $x -DVJ_HY_AHEAD=${A:-1} -DVJ_HY_VGPR=48 "$@"; done
