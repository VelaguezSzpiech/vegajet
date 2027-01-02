#!/bin/bash
# Same production CPU stand-in as prod/study/replay_all.sh
set -eu
P=/srv/dev/projects/hy41-flash; cd "$P/spd/src"
O=/srv/dev-bulk/builds/hy41/s1227b/spd/$1; X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; . /srv/dev-bulk/builds/hy41/merged/v1/merged_arm.sh; export TMPDIR=$O/tmp
ctx=$2; fmt=$3; shift 3; log=$O/replay-$ctx.log
C=(); for q in "$@"; do C+=(--case "$q"); done
MEM=4G $P/heavy.sh env VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 VJ_HY41_PATCH_CHECK=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_DIRECT=4 LAUNCH_LOG=$O/tmp/l SLIDE_K=66 CWSR=20930560 MODINDEX=$O/index_all.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 175 $O/replay_all --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context $ctx --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${DRAFT[@]}" --cache $fmt --prompt-mod $O/pmod --prompt-way 26 --arm "$ARM" "${C[@]}" > "$log" 2>&1
tail -3 "$log"
