#!/bin/bash
# core-old.sh: the same forecast with timeline for the present base (probe and module of bundle1)
O=/srv/dev-bulk/builds/hy41/attn/lin; export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
export VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 REPS=1 ROUNDS=1 POS=1200 TIMELINE=/tmp/claude-1000/s/575465957431/scratchpad/old1200.txt
cd /srv/dev/projects/hy41-flash/attn/src; exec timeout 900 taskset -c 0-5 $O/sim6/forecast $O/old/lin_gpu $O/old/mod
