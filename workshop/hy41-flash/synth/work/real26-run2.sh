#!/bin/bash
# run.sh NAME base|gu64 six|speed   One load, one arm. six: first run (one step, then a few), six short texts with logits on file, new tokens, 1200 tokens; the base also runs the one-bit nudge. speed: only new and 1200.
# Order: base six, gu64 six, base speed, gu64 speed. Each starts below 50 C card memory (waits before the queue).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden
n=$1; D=/srv/dev-bulk/builds/hy41/synth/dumps/$n; mkdir -p $D
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
case $2 in base) A=$C@card@lines@site@ahead@two; K=$O/pack-lin.txt;; gu64) A=$C+gu64@card@lines@site@ahead@two; K=$O/pack-gu64.txt;; *) exit 2;; esac
at() { seq -s, $1 $2; }; cs=()
if [ "$3" = six ]; then cs+=(--case one:zeros=1:0: --case few:zeros=1:5:)
  for c in en:$G/en.i32:24:$(at 30 53) de:$G/de.i32:24:$(at 37 60) code:$G/code.i32:24:$(at 32 55) tool:$G/tool.i32:24:$(at 219 242) zero:zeros=40:24:$(at 39 62) own:$R/synth/work/own140.i32:24:$(at 139 162); do
    cs+=(--case $c); [ $2 = base ] && cs+=(--case n$c:nudge); done; fi
cs+=(--case new:$G/en.i32:110: --case long:$R/core/work/long1200.i32:4:)
if [ $2 = base ] && [ "$3" = speed ]; then      # spread of the yardstick: code again without change, 8 different one-bit nudges on it, one other nudge on each other text
  cs+=(--case code:$G/code.i32:24:$(at 32 55)); for k in 1 7 100 500 1000 1700 2400 3071; do cs+=(--case code_n$k:$G/code.i32:24:$(at 32 55):nudge=$k); done
  for c in en:$G/en.i32:24:$(at 30 53) de:$G/de.i32:24:$(at 37 60) tool:$G/tool.i32:24:$(at 219 242) zero:zeros=40:24:$(at 39 62) own:$R/synth/work/own140.i32:24:$(at 139 162); do cs+=(--case ${c%%:*}_n1000:${c#*:}:nudge=1000); done; fi
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
echo "start: hottest memory $m C"; cd $R/synth/work
exec $R/card.sh -d "Measures every word of a text with $([ $2 = base ] && echo 'the present best variant' || echo 'a faster way to compute the experts'), short and long text, to compare both variants" -p synth-gu64 -c 0,1,2 -t 170 $n -- \
  sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine2 --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --out $D --code-list $K --arm $A "${cs[@]}"
