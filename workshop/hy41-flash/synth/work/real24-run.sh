#!/bin/bash
# run.sh NAME first   first run of @lines, trace of the base arm and idle time of new tokens in one load. Waits (at most 15 min, before the queue) until all cards are below 45 C.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real24; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
n=$1; C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside; G=$R/ref/work/golden; LONG=$R/core/work/long1200.i32
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=/srv/dev-bulk/builds/hy41/synth/dumps/$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
cd $R/synth/work
# temperatures as the queue's own page shows them: no further reader of the sensors
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; c=json.load(sys.stdin)["cards"]; print(max(x["memory"] for x in c), max(x["junction"] for x in c))' 2>/dev/null; }
for i in $(seq 90); do read -r m j <<< "$(hot)"; [ -n "$m" ] && [ "${m%.*}" -lt ${MAXC:-45} ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below ${MAXC:-45} C within 15 minutes, or no temperature: not started"; exit 6; }
echo "before the queue: hottest memory $m C, hottest junction $j C"
B=$C+split_r2@card@send@site; L=$C+split_r2@card@lines@site2   # base since 06:00 | the same with 64-byte lines
e=(sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $O/pack-base.txt,$O/pack-lines.txt)
case $2 in
first) exec $R/card.sh -d "Runs a smaller data format between the cards for the first time, checks it bit by bit, then measures every program of one word on the present best variant" -m trace -c 0,1,2 -t 180 $n -- \
  "${e[@]}" --profile --profile-case long --profile-at 8:28,1090:1120 --arm $B@lean,$L@lean,$L@ahead,$B@ahead --case one:zeros=1:0: --case few:zeros=1:5: --case new:$G/en.i32:110: --case given:$R/synth/work/own140.i32:1: --case long:$LONG:1:;;
trace) e[$((${#e[@]}-1))]=$O/pack-base.txt      # the base arm alone, short: the long run stopped at 82 C
  exec $R/card.sh -d "Measures every program of one word on the present best variant, at a short and at a long text" -m trace -c 0,1,2 -t 140 $n -- \
  "${e[@]}" --profile --profile-case long --profile-at 8:28,1090:1120 --arm $B@ahead --case long:$LONG:1:;;
*) echo "run.sh NAME first|trace"; exit 2;;
esac
