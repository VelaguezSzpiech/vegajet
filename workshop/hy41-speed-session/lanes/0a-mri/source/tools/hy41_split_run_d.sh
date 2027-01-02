#!/bin/bash
# run.sh NAME trace3|speed   lane split, build split5. trace3: is the choice of the experts slow because its code is cold? Own clock of the choice in the real step.
#  L1 pack-cold.txt: no code of the choice is fetched ahead. L2 pack-fetch.txt: finished waves of split_first2 load it into the L2.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split5; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
export VJ_LANE=split; echo "== build split5, see BUILD-COMMIT: $(cat $O/BUILD-COMMIT)"; n=$1; X=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside; T1=@card@lean@site T2=@card@lean@site2
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=$O/dump-$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
e=(sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D)
cd $R/split/work; A=$X$T1 P=$X+split_r2@log Q=$X+split_r3@log
case $2 in
trace3) exec $R/card.sh -d "Finds out in the real model why choosing the experts takes so long: is the program code of this step not yet loaded when it is needed" -m trace -c 0,1,2 -t 180 $n -- "${e[@]}" --code-list $O/pack-cold.txt,$O/pack-fetch.txt \
  --arm $A,$P$T1,$P@hotdata$T1,$P@hotcode$T1,$P$T2,$Q$T1,$Q@hotcode$T1,$Q$T2 --case one:zeros=1:0:0 --case long:$O/long120.i32:2:;;
*) echo "run.sh NAME trace3"; exit 2;;
esac
