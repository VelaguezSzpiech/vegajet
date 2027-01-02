#!/bin/bash
# run29.sh NAME nudges|gu64   nudges: base, six texts + nudge=1..8 on each (logits of the 24 positions), new and 1200 tokens. gu64: six texts as in real26b, new and 1200 tokens. Rule: src/proofs/synth-gu64/RULE.md
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1; D=/srv/dev-bulk/builds/hy41/synth/dumps/$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2; at() { seq -s, $1 $2; }
T=(en:$G/en.i32:30:53 de:$G/de.i32:37:60 code:$G/code.i32:32:55 tool:$G/tool.i32:219:242 zero:zeros=40:39:62 own:$R/synth/work/own140.i32:139:162); cs=(--case one:zeros=1:0:)
for t in "${T[@]}"; do IFS=: read c f a b <<< "$t"
  if [ $2 = gu64 ]; then cs+=(--case $c:$f:24:$(at $a $b)); else cs+=(--case $c:$f:24:$b); for k in 1 2 3 4 5 6 7 8; do cs+=(--case ${c}_n$k:$f:24:$b:nudge=$k); done; fi; done
[ $2 = rest ] && { cs=(--case one:zeros=1:0: --case own:$R/synth/work/own140.i32:24:162); for k in 4 5 6 7 8; do cs+=(--case own_n$k:$R/synth/work/own140.i32:24:162:nudge=$k); done; }
cs+=(--case new:$G/en.i32:110: --case long:$R/core/work/long1200.i32:4:)
case $2 in nudges|rest) A=$C@card@lines@site@ahead@two; K=$O/pack-lin.txt; P=(-m exact); d="Measures how far the smallest possible input change moves the answers of the present best variant, as yardstick for accuracy";;
  gu64) A=$C+gu64@card@lines@site@ahead@two; K=$O/pack-gu64.txt; P=(-p synth-gu64); d="Checks accuracy and speed of a faster way to compute the experts, short and long text, before it becomes the standard";; *) exit 2;; esac
cd $R/synth/work
exec $R/card.sh -d "$d" "${P[@]}" -c 0,1,2 -t 175 $n -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine4 --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $K --arm $A "${cs[@]}"
