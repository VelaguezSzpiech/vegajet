#!/bin/bash
# replay_all.sh LOG CONTEXT CASE...    decode-only program on the CPU stand-in: lists, addresses, order; weights are zeros. CASE as for the engine. PROG, EXTRA from outside
log=$1 ctx=$2; shift 2; P=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prod; X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; . /srv/dev-bulk/builds/hy41/merged/v1/merged_arm.sh; B=/srv/dev-bulk/builds/hy41/s1227b/spc; export TMPDIR=$B/tmp HY41_PRE_INTERVALS=1
C=(); for q in "$@"; do C+=(--case "$q"); done
$P/heavy.sh env VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 $ENVS LAUNCH_LOG=$B/tmp/l SLIDE_K=66 CWSR=20930560 MODINDEX=$B/pair/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout ${LIMIT:-600} $B/pair/replay --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context $ctx --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${DRAFT[@]}" $EXTRA --prompt-mod $B/pair/pmod --prompt-way 31 --prompt-rows 128 --arm ${ARMS:-$ARM} "${C[@]}" > $log 2>&1; echo "rc=$?" >> $log
