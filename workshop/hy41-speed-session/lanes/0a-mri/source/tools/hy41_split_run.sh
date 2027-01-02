#!/bin/bash
# run.sh NAME bits|trace   lane split. bits: built kernels value by value on one card (first build, then the corrected one), then ONE step of the real model per arm with a dump of every layer.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split2; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
export VJ_LANE=split; echo "== build split2 from commit 31c9de90"; n=$1; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2; S=$U+split_q
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=$O/dump-$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
if [ "$2" = inside ]; then                                      # on the cards
  export VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1; all=$(seq -s, 0 41)
  drained() {                                                   # the arena of the process before is released a moment after it ends: at most 20 s
    for i in $(seq 40); do u=0; for d in /sys/class/drm/card*/device; do [ "$(cat $d/mem_info_vram_total 2>/dev/null || echo 0)" -gt 30000000000 ] && [ "$(cat $d/mem_info_vram_used)" -gt 500000000 ] && u=1; done
      [ $u = 0 ] && { echo "== cards drained after $i looks"; return 0; }; sleep 0.5; done; echo "== memory of the cards still in use after 20 s"; return 1; }
  if [ "$5" = trace ]; then                                     # 40 stamped steps from position 10 and 40 from position 1000 per arm, split_q with its own clock stamps (@log): no speed claim
    exec $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack.txt --arm $U,$S@log --case long:$O/long1044.i32:2: --stamp long:10:40 --stamp long:1000:40
  fi
  if [ "$3" = first ]; then echo "== PROBE first build"; $O/split_probe /srv/dev-bulk/builds/hy41/split/mod $M $O/inputs.f32 $all; echo "== first build $?"; drained || exit 8; fi
  echo "== PROBE corrected build"; $O/split_probe $O/mod $M $O/inputs.f32 $all; b=$?
  echo "== probe result: corrected $b"; [ $b = 0 ] || exit 9          # not identical: no step of the model
  drained || exit 8
  exec $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack.txt --arm $U,$S --case one:zeros=1:0:0
fi
cd $R/split/work
case $2 in
bits) exec $R/card.sh -d "Finds the first value that differs when the three cards share the query and key matrices, then repeats one step of the real model with the corrected kernel" -m exact -c 0,1,2 -t 180 $n -- $O/run.sh $n inside $M;;
trace) exec $R/card.sh -d "Measures in the real model how long the cards wait for each other when they share the query and key matrices, at short and at long context" -m trace -c 0,1,2 -t 180 $n -- $O/run.sh $n inside $M x trace;;
*) echo "run.sh NAME bits|trace"; exit 2;;
esac
