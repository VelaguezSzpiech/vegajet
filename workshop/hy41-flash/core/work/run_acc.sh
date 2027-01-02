#!/bin/bash
# run_acc.sh NAME 1|2   Accuracy at 200000 and 1000000 tokens: 30 given tokens of a real text, the whole logits of each, first and varied seed.
# 1 = plain arm with and without the one-bit nudge -> dump-acc/plain; 2 = fused and full arm in one load -> dump-acc/multi/e0, e1.
# Report: python3 -B core/src/tools/hy41_accuracy_report.py /srv/dev-bulk/builds/hy41/core/dump-acc multi/e0 multi/e1
set -u; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/core; D=$O/dump-acc; T=$R/ref/work/golden/en.i32
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-0000
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
F=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+stripecore
case $2 in 1) A=q8s+stripecore; S=plain; N="nudge";; 2) A="$F,$F+beside@next@send@card"; S=multi; N=;; *) exit 2;; esac
rm -rf $D/$S; mkdir -p $D/$S; cs=()
for v in o v; do for p in 200000:200 1000000:1m; do b=${p%:*}; at=$(seq -s, $b $((b+29)))
  cs+=(--case-start $b --case $v${p#*:}:$T:0:$at); [ -n "$N" ] && cs+=(--case-start $b --case $v${p#*:}n:$T:0:$at:nudge); done; done
X=(--model ${M}1-of-00002.gguf --table ${M}2-of-00002.gguf --mod $O/mod --context 1048576 --router-bf16 --seed-cache $O/seed-long1200.bin --check-bounds --seed-refill v200 --out $D/$S --arm "$A" "${cs[@]}")
if [ "${REPLAY:-}" ]; then VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 $REPLAY "${X[@]}"; exit; fi       # CPU stand-in, work/acc1
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/core/work; exec $R/card.sh -d "Checks that the fast variants give the same answers as the plain one with 200000 and 1000000 words of context, part $2 of 2" -m exact -c 0,1,2 -t 175 $1 -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine "${X[@]}"
