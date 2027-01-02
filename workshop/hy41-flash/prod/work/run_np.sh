#!/bin/bash
# run_np.sh NAME CONTEXT CACHE "DESC" CASE...   decode-only program with the packed cache on the three cards. KIND from outside (default exact), SEC limit
set -uo pipefail; n=$1 ctx=$2 cache=$3 d=$4; shift 4; P=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prod; X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; . /srv/dev-bulk/builds/hy41/merged/v1/merged_arm.sh
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do tr -d ' ' <$f | tr '\n' ','; done; done; }; a=$(ras)
C=(); for q in "$@"; do C+=(--case "$q"); done
VJ_LANE=prod TAIL=${TAIL:-40} $P/card.sh -c 0,1,2 -t ${SEC:-180} -m "${KIND:-exact}" -d "$d" $n -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 VJ_HY41_LOAD=fast $P/memguard.sh 20 ${PROG:-$O/hy41_np} --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context $ctx --cache $cache --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${DRAFT[@]}" ${EXTRA:-} --arm $ARM "${C[@]}"; rc=$?
b=$(ras); [ "$a" = "$b" ] && echo "RAS unchanged rc=$rc" || { echo "RAS counters changed: $n" | tee $P/prod/work/NO-CARDS; exit 9; }; exit $rc
