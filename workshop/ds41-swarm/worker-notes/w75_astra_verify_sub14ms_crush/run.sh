#!/bin/bash
set -eu
ulimit -c 0
export CTX=${CTX:-1024} TMPDIR=$PWD/tmp VEGAJET_DS41_VERIFY=$1 VJ_DS41_VERIFY_MICRO_AUDIT=1 VJ_DS41_DSPARK=1 VEGAJET_MTP_OVERLAY=$MNT/ai-active/models/deepseek/v4.1-flash-1214-mtp-overlay VEGAJET_DSPARK_SHORTLIST=$PWD/../lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin OMP_NUM_THREADS=2
unset VJ_ALLOW_GPU
nice -n15 tmp/probe $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d >logs/$2$1.out 2>logs/$2$1.err
rg '^result .*rank=0' logs/$2$1.out
