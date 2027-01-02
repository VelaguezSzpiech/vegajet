#!/bin/bash
# ahead-run.sh guard|speed FORM NAME   FORM next or ahead.
# K = X@card (real17speed2: @join loses 245 to 300 us, @card wins 170 to 190). guard: K@lean, then K@FORM, two steps each (the second one is recorded while the first runs), then stop. few: five generated tokens. speed: paired, prompt tokens and 120 new tokens.
E=${ENGINE:-merged3}; R=/srv/dev/projects/hy41-flash; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; D=/srv/dev-bulk/builds/hy41/ffn/join; P=$R/ref/work/golden
K=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside@card@site; n=$3; F=$K@$2
[[ $2 = next || $2 = ahead ]] && [ -n "$n" ] || exit 2
(cd $D/mod-next && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
case $1 in
guard) gate=(-m exact); arms=$K@lean,$K@next,$F; [ $2 = next ] && arms=$K@lean,$F; d="Runs two steps of the real model, the second one prepared while the first is computed, compares the results bit by bit and reads the error flags"; c=(--case two:zeros=1:2:);;
few) gate=(-m exact); arms=$K@lean,$F; d="Runs eight steps of the real model prepared ahead of time, compares the results bit by bit and reads the error flags"; c=(--case few:zeros=1:8:);;
speed) gate=(-p hy41_ahead); L=$R/core/work/long1200.i32
  arms=$K@lean,$K@next,$K@ahead,$K@lean; d="Measures whether preparing the next word while this word is computed removes the pause between two words, for given and for newly made words"
  c=(--case en:$P/en.i32:12: --case long:$L:12: --case new:$P/en.i32:120:);;
*) exit 2;;
esac
cd $R/ffn/work; exec $R/card.sh -d "$d" "${gate[@]}" -c 0,1,2 -t 180 $n -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $D/$E/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --mod $D/mod-next --code-list /srv/dev-bulk/builds/hy41/synth/real16/pack.txt --context 2048 --router-bf16 --arm "$arms" "${c[@]}"
