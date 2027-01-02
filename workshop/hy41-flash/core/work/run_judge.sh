#!/bin/bash
# run_judge.sh NAME 1|2   Accuracy rule of 25 Dec: per case, largest logit difference <= 3 x the median of eight one-bit nudges, no best token changed.
# Fixed before the run: 30 given tokens of en.i32 at 200000 and 1000000, original keys, nudge=1..8 (which input value gets its last bit flipped).
# 1 = plain arm, its eight nudges -> dump-judge/plain; 2 = five arms -> dump-judge/arms/e0..e4. g200, g1m: 24 generated tokens without dumps, so that @next really records ahead.
# Judge: python3 -B core/src/tools/hy41_accuracy_judge.py /srv/dev-bulk/builds/hy41/core/dump-judge
set -u; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/core; D=${DUMP:-$O/dump-judge}; T=$R/ref/work/golden/en.i32
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-0000; P=${PROGRAM:-$O/hy41_engine}
(cd $O/mod && awk '{print $1"  "$NF}' SHA256SUMS | sha256sum -c --quiet) || exit 3
[ -s $O/en4.i32 ] || head -c 16 $T > $O/en4.i32
F=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+stripecore
case $2 in 1) A=q8s+stripecore; S=plain; N="1 2 3 4 5 6 7 8";; 2) A="$F,$F@next@send@card,$F@next@lines@card,$F+beside,$F+beside@next@send@card"; S=arms; N=;; *) exit 2;; esac
rm -rf $D/$S; mkdir -p $D/$S; cs=()
for p in 200000:o200 1000000:o1m; do b=${p%:*}; at=$(seq -s, $b $((b+29))); cs+=(--case-start $b --case ${p#*:}:$T:0:$at)
  for n in $N; do cs+=(--case-start $b --case ${p#*:}n$n:$T:0:$at:nudge=$n); done; done
cs+=(--case-start 200000 --case g200:$O/en4.i32:24 --case-start 1000000 --case g1m:$O/en4.i32:24)
X=(--model ${M}1-of-00002.gguf --table ${M}2-of-00002.gguf --mod $O/mod --context 1048576 --router-bf16 --seed-cache $O/seed-long1200.bin --check-bounds --out $D/$S --arm "$A" "${cs[@]}")
E1="VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1"
if [ "${REPLAY:-}" ]; then env $E1 VJ_ALLOW_GPU=1 timeout 900 $REPLAY "${X[@]}"; exit; fi       # CPU stand-in, work/check
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/core/work; exec $R/card.sh -d "Checks that the fast variants give the same answers as the plain one with 200000 and 1000000 words of context, part $2 of 2" -m exact -c 0,1,2 -t 175 $1 -- \
  env $E1 $R/memguard.sh 20 $P "${X[@]}"
