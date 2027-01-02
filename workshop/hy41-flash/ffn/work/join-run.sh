#!/bin/bash
# join-run.sh one|ab NAME   Mixing sites inside the product before them (arm form @join). one: a single step, address check and status only.
R=/srv/dev/projects/hy41-flash; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; D=/srv/dev-bulk/builds/hy41/ffn/join; P=$R/ref/work/golden; L=$R/core/work/long1200.i32
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2
(cd $D/mod-run && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
case $1 in
one) gate=(-m exact); arms=$A@join; d="Runs one single step of the real model with the mixing steps built into the matrix steps before them, and reads the error flags"; c=(--case one:zeros=1:0:);;
ab) gate=(-p hy41_site_joins); arms=$A,$A@join,$A,$A@join; d="Measures whether mixing steps built into the matrix steps before them make the real model faster, both variants taking turns"
  mkdir -p $D/dump-$2; c=(--out $D/dump-$2 --case long:$L:12:1199 --case en:$P/en.i32:120:);;
*) exit 2;;
esac
cd $R/ffn/work; exec $R/card.sh -d "$d" "${gate[@]}" -c 0,1,2 -t 180 $2 -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $D/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --mod $D/mod-run --context 2048 --router-bf16 --arm "$arms" "${c[@]}"
