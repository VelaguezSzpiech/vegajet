#!/bin/bash
# run28.sh NAME PROOFS ARMLIST   Joins against the base in one load: ARMLIST = comma list of additions to the base ("" = base), alternating. Six texts only in the first two entries' worth of cases; tokens of every case are compared.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
a=; IFS=, read -ra L <<< "$3,end"; for x in "${L[@]}"; do [ "$x" = end ] || a+=${a:+,}$B$x; done
cd $R/synth/work
exec $R/card.sh -d "Compares the present best variant with small improvements of other lanes, alternating in one load, short and long text" -p $2 -c 0,1,2 -t 170 $n -- \
  $R/synth/work/slide/alone.sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine4 --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt --arm "$a" --case one:zeros=1:0: --case new:$G/en.i32:110: --case code:$G/code.i32:110: --case long:$R/core/work/long1200.i32:4:
