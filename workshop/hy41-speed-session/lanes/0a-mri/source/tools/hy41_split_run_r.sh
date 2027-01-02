#!/bin/bash
# run.sh NAME one   lane split, part B (split_r). one: ONE step of the real model per arm (U, U+split_r) with a dump of every layer; then hy41_split_same.py D/e0/one.hyg D/e1/one.hyg
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split3; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
export VJ_LANE=split; echo "== build split3 from commit 3388d404"; n=$1; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2; S=$U+split_r
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=$O/dump-$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
cd $R/split/work
case $2 in
one) exec $R/card.sh -d "One step of the real model with the expert choice shared by the three cards, next to one step of today's program, and compares every layer bit by bit" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack.txt --arm $U,$S --case one:zeros=1:0:0;;
*) echo "run.sh NAME one"; exit 2;;
esac
