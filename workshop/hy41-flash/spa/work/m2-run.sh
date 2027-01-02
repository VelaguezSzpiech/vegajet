#!/bin/bash
# Private CPU stand-in only; link requires the instrumented, no-KFD object.
set -euo pipefail
P=/srv/dev/projects/hy41-flash; cd $P/spa/src
O=/srv/dev-bulk/builds/hy41/s1227b/spa/m2; X=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; . /srv/dev-bulk/builds/hy41/merged/v1/merged_arm.sh; export TMPDIR=$O/tmp
log=$O/$1.log; shift; test ! -e "$log"
grep -aq 'AB MATCHED' $O/replay
C=(); k=0
add() { local n=$1 g=$2; k=$((k+1)); C+=(--case "sw-at-$(((n-1)/128*128))-case$k:zeros=$n:$g:"); }
if (($#)); then for x in "$@"; do add "${x%:*}" "${x#*:}"; done
else
 for n in 2047 2048 2049; do for g in 2 3 4 5; do add $n $g; done; done
 for n in 36860 36864 36865 36867 36868 36872 65536 190463 190464 200000 262144 524288 980144 1048568; do
   for g in 2 3 4 5; do add $n $g; done
 done
 for g in 2 3 4 5; do add $((1048576-g)) $g; done
 add 1048576 0
fi
MEM=4G $P/heavy.sh env JUNK=1 ARG_CHECK=1 VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 VJ_HY41_PATCH_CHECK=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_DIRECT=4 SLIDE_K=${SLIDE_K:-66} CWSR=20930560 MODINDEX=$O/index_all.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 300 $O/replay --model $X-00001-of-00002.gguf --table $X-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 1048576 --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${DRAFT[@]}" --cache q5 --prompt-mod $O/pmod --prompt-way 31 --prompt-rows 128 --arm "$ARM" "${C[@]}" > "$log" 2>&1
grep -E 'AB TOTAL|AB MATCHED|^JUNK CHECK|CHECK launches seen|^CHECK card ' "$log"
grep -q '^JUNK CHECK PASS$' "$log" && grep -q '^AB MATCHED' "$log" && ! grep -Eq 'AB FAULT|JUNK FAIL|outside every buffer of the card: [1-9]|[1-9][0-9]* outside their buffer|different [1-9]' "$log"
