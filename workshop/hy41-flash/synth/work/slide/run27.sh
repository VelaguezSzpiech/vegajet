#!/bin/bash
# run27.sh   Base arm, VJ_VA_SLIDE=1. Six texts with all logits on file (compare with dumps/real26a), new tokens, 1200 tokens; last case: products of layers 5, 22, 35 issued twice in a row (cold, then warm L2), stamped.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden
n=${1:-real27slide}; D=/srv/dev-bulk/builds/hy41/synth/dumps/$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
at() { seq -s, $1 $2; }; cs=(--case one:zeros=1:0: --case few:zeros=1:5:)
for c in en:$G/en.i32:24:$(at 30 53) de:$G/de.i32:24:$(at 37 60) code:$G/code.i32:24:$(at 32 55) tool:$G/tool.i32:24:$(at 219 242) zero:zeros=40:24:$(at 39 62) own:$R/synth/work/own140.i32:24:$(at 139 162); do cs+=(--case $c); done
cs+=(--case new:$G/en.i32:110: --case long:$R/core/work/long1200.i32:4: --case again:$G/en.i32:110: --stamp again:60:40 --twice 5,22,35)
cd $R/synth/work
exec $R/card.sh -d "Checks that a new memory start address per program leaves every result unchanged; it may cure the fault at program start" -m exact -c 0,1,2 -t 150 $n -- \
  sh -c 'uptime; exec "$@"' sh env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine3 --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack-lin.txt --arm $A "${cs[@]}"
