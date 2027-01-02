#!/bin/bash
# codepack-run.sh smoke|ab NAME   Real model with today's code, packed code and packed code with tails in one load.
R=/srv/dev/projects/hy41-flash; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; D=/srv/dev-bulk/builds/hy41/ffn/codepack; P=$R/ref/work/golden; L=$R/core/work/long1200.i32
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s
case $1 in
smoke) gate=(-m exact); d="One step of the real model with all kernel code packed into one place, checks that the new code layout runs and ends cleanly"
  c=(--case zero@tail:zeros=1:1:);;
ab2) gate=(-p hy41_site_code_lookup); d="Compares whole tokens of the real model with a faster kernel lookup on the host and early loading of the code of the small mixing steps"
  for i in 1 2; do for f in @old "" @site @tail; do c+=(--case a$i$f:$P/en.i32:120:); done; done
  for f in @old "" @site; do c+=(--case long$f:$L:12:); done
  for f in "" @site; do c+=(--case prof$f:$P/de.i32:40:); done; c+=(--profile --profile-case prof);;
ab) gate=(-p hy41_code_pack); d="Compares whole steps of the real model with kernel code as today, packed together, and packed with early loading of the next kernel"
  for i in 1 2 3; do for f in "" @pack @tail; do c+=(--case a$i$f:$P/en.i32:120:); done; done
  for f in "" @tail; do c+=(--case long$f:$L:12:); done
  for f in "" @pack @tail; do c+=(--case prof$f:$P/de.i32:40:); done; c+=(--profile --profile-case prof);;
esac
cd $R/ffn/work; exec $R/card.sh -d "$d" "${gate[@]}" -c 0,1,2 -t 180 $2 -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $D/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --mod $D/mod --code-list $D/pack.txt --context 2048 --router-bf16 --arm $A "${c[@]}"
