#!/bin/bash
# run_a.sh NAME   Part A (split_q) on the base arm, ONE load: first a single token with base, split_q, split_q with clocks; the program ends there if one differs in any bit
# or reports a status (--first). Then 600 positions with stamps at 10..49 and 400..439 for all three.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split7; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; n=$1; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
[ -n "$n" ] || { sed -n 2,3p $0; exit 2; }
M=$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; T=$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf; D=/srv/dev-bulk/builds/hy41/split/dumps/$n; export VJ_LANE=split; cd $R/split/work
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
[ "$(sha256sum $O/hy41_engine | cut -c1-64)" = "$(cut -c1-64 $O/ENGINE.sha256)" ] || { echo "engine is not the tested one"; exit 3; }
mkdir -p $D
health() { for c in /sys/class/drm/card[0-9]/device; do [ -d $c/ras ] && echo "RAS $1 $(basename $(readlink -f $c)) $(tr '\n' ' ' < $c/ras/umc_err_count)"; done; }
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(max(x["memory"] for x in json.load(sys.stdin)["cards"]))' 2>/dev/null; }
for i in $(seq 180); do m=$(hot); [ -n "$m" ] && [ "${m%.*}" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 30 minutes, or no temperature: not started"; exit 6; }
echo "before the queue: hottest memory $m C"; health before; t0=$(date +%s)
B=$U+split_r2@card@send@site@lean; Q=$U+split_q+split_r2@card@send@site2@lean; L=$U+split_q+split_r2@log@card@send@site3@lean
$R/card.sh -d "First run of a program in which every card computes a third of the first attention products: one word compared bit by bit, and only if equal its clocks on a longer text" -m trace -c 0,1,2 -t 150 $n -- \
  sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $M --table $T --mod $O/mod --context 2048 --router-bf16 --out $D \
  --code-list $O/pack-base.txt,$O/pack-q.txt,$O/pack-qlog.txt --first one --case one:zeros=1:0:0 --case long:$R/split/work/long600.i32:1: --stamp long:10:40 --stamp long:400:40 --arm $B,$Q,$L
r=$?; health after; echo "kernel log since the start:"; journalctl -k --no-pager -o short --since "@$t0" 2>/dev/null | grep -iE 'amdgpu|kfd|mce|ras|xid|aer' | tail -20; echo "run rc $r"; exit $r
