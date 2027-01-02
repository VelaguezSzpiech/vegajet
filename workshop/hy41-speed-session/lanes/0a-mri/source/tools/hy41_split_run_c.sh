#!/bin/bash
# run.sh NAME one|trace|one2|trace2|speed   lane split, part B with +beside@card (X@card against X+split_r@card). one: one step per arm. trace: today, split_r with clock log, split_r plain; one step, then 1044 positions, 40 stamped steps from 10 and from 1000, no speed claim
# (split_pick and the shared product beside it get ONE stamp together).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split4; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
export VJ_LANE=split; echo "== build split4, see BUILD-COMMIT: $(cat $O/BUILD-COMMIT)"; n=$1; X=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside; A=$X@card@lean@site; B=$X+split_r@card@lean@site; L=$X+split_r@log@card@lean@site; C=$X+split_r2@card@lean@site; D2=$X+split_r2@log@card@lean@site; E=$X@log@card@lean@site
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=$O/dump-$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
e=(sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack.txt)
cd $R/split/work
case $2 in
one) exec $R/card.sh -d "One step of the real model with the shared expert choice on top of the newest program, next to one step without it, and compares every layer" -m exact -c 0,1,2 -t 180 $n -- "${e[@]}" --arm $A,$B --case one:zeros=1:0:0;;
trace) exec $R/card.sh -d "Measures in the real model how long the cards wait for each other when they share the choice of the experts, at short and at long context" -m trace -c 0,1,2 -t 180 $n -- "${e[@]}" --arm $A,$L,$B --case one:zeros=1:0:0 --case long:$O/long1044.i32:2: --stamp long:10:40 --stamp long:1000:40;;
one2) exec $R/card.sh -d "One step of the real model with the faster expert choice shared by three cards, next to one step without it, and compares every layer" -m exact -c 0,1,2 -t 180 $n -- "${e[@]}" --arm $A,$C --case one:zeros=1:0:0;;
trace2) exec $R/card.sh -d "Measures in the real model where the time goes in the choice of the experts, in the program used today and in the shared one" -m trace -c 0,1,2 -t 180 $n -- "${e[@]}" --arm $A,$E,$D2,$C --case one:zeros=1:0:0 --case long:$O/long600.i32:2: --stamp long:10:40 --stamp long:400:40;;
speed) G=$R/ref/work/golden                                  # only after the trace: forecast >= 200 us and the proof committed
  exec $R/card.sh -d "Measures how much time per word is saved when the three cards share the choice of the experts, on long, short and newly written text" -p hy41_split_r -c 0,1,2 -t 180 $n -- "${e[@]}" --arm $A,$C,$A,$C --case long:$R/core/work/long1200.i32:12:1199 --case en:$G/en.i32:12:0,1,16 --case new:$G/de.i32:110:;;
*) echo "run.sh NAME one|trace|one2|trace2|speed"; exit 2;;
esac
