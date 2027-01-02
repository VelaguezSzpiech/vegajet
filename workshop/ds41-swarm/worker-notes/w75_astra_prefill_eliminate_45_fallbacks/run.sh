#!/bin/bash
set -eu
export VJ_DS41_FAST_PREFILL=1 VJ_DS41_BATCH_TRUNK=1 VJ_DS41_PREFILL_M=256 VJ_DS41_PREFILL_TRACE=1
./$1 $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d >$1.tsv 2>$1.log || { tail $1.log; exit 1; }
tail -4 $1.log; awk '{print $2,$3}' $1.tsv | sort | uniq -c
