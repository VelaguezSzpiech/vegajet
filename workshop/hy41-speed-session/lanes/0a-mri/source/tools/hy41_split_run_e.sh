#!/bin/bash
# run.sh NAME selffetch   lane split, build split6: does ffn_early win when its own finished groups load the code of the choice into the L2 (code list "self")?
# Lists: @site base, @site2 self, @site3 base with clocks, @site4 self with clocks, @site5 split_r2 with its fetch. Every list holds the kernels of its arm only.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split6; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
export VJ_LANE=split; echo "== build split6, see BUILD-COMMIT: $(cat $O/BUILD-COMMIT)"; n=$1; X=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside; F=@card@lean@send
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=$O/dump-$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
e=(sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D)
cd $R/split/work; A=$X$F@site; B=$X$F@site2; C=$X+split_r2$F@site5
case $2 in
selffetch) exec $R/card.sh -d "Finds out in the real model whether choosing the experts gets faster when its program code is loaded shortly before it is needed" -m trace -c 0,1,2 -t 180 $n -- "${e[@]}" \
  --code-list $O/pack-base.txt,$O/pack-self.txt,$O/pack-log.txt,$O/pack-log-self.txt,$O/pack-r2.txt --arm $A,$X@log$F@site3,$X@log$F@site4,$B,$C,$A,$B,$C --case one:zeros=1:0:0 --case long:$O/long300.i32:2:;;
*) echo "run.sh NAME selffetch"; exit 2;;
esac
