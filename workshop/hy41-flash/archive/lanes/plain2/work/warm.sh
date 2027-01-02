#!/bin/bash
# Experiment, no forecast: private simulator copy whose level 2 already holds the first N bytes that the waves read. warm.sh split|lin BYTES...
S=/srv/dev-bulk/builds/hy41/plain2/sim; export VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 REPS=1 ROUNDS=1 POS=14; k=$1; shift
P=/srv/dev-bulk/builds/hy41/split7; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; export HY41_PART1=$M
for w in ${*:-0 1000000 2000000 3000000 3800000}; do echo "== $k warm $w"; export SIM_PAR="{\"warm\": $w}"
if [ $k = split ]; then timeout 900 $S/forecast $P/split_probe $P/mod $M /srv/dev-bulk/builds/hy41/split2/inputs.f32 5; else timeout 900 $S/forecast /srv/dev-bulk/builds/hy41/attn/lin_gpu /srv/dev-bulk/builds/hy41/attn/mod/lin; fi 2>&1 | grep -aE "^vj_hy41_(split|lin|ffn|q8s_in)|FAIL|rc=|rror" | cut -c1-140; done; echo end
