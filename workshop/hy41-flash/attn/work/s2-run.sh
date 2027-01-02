#!/bin/bash
# s2-run.sh NAME first|speed      race S2: today | gate rows early (no exchange) | split_lin. All arms in one load; bits of all six texts compared.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/attn/s2; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1; D=$O/dumps/$n; mkdir -p $D
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin; f=@card@lines@site
A=$C+split_r2$f@ahead@two; E=$C+split_r2$f@ahead@two@gate${GATE:-32-16}; S=$C+split_lin+split_r2${f}2@ahead@two@gate${GATE:-32-16}
at() { seq -s, $1 $2; }
case $2 in
first) arms=$A,$S; cs=(--case one:zeros=1:0:); t=150; w="First single step of a version in which the three cards share the reading of two matrices, checked against today's result" ;;
speed) O=/srv/dev-bulk/builds/hy41/attn/s2b; arms=$A,$E,$S,$A,$E,$S; t=180; w="Measures three versions of the whole step on short and long text: today, better filled first part, and matrices shared by the three cards"
  # the coordinator's list for the heat: texts as bits for A and S once, new for all six, long for the first round
  cs=(); for c in en:$G/en.i32:24:$(at 30 53) de:$G/de.i32:24:$(at 37 60) code:$G/code.i32:24:$(at 32 55) tool:$G/tool.i32:24:$(at 219 242); do cs+=(--case $c --only ${c%%:*}=0+2); done
  cs+=(--case new:$G/en.i32:110: --case long:$R/core/work/long1200.i32:4: --only long=0+1+2) ;;
*) exit 2 ;; esac
cd $R/attn/src
exec $R/card.sh -d "$w" -p attn-split-lin -c 0,1,2 -t $t $n -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack-base.txt,$O/pack-split.txt --arm $arms "${cs[@]}"
