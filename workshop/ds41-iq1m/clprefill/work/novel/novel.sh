#!/bin/bash
# novel.sh read --cpu|NAME ROUTE... | make | score --cpu : a NOVEL as the tail at 1,047,552 words (text: mknovel.py). Coordinator only for NAME.
# read : 12,288 words with the existing tile reader (clctx b/long11, float, nothing of it changed), needle, fork of the last 1,280 words. PARTIAL = the same command with a new NAME goes on.
# make : CPU. mark of the state -> plain text mark (restamp), then front n20k repeated 51 times + this tail = pn1m.state (935 MB) and pn1m.ids. Needs the room of p1m.state: that file is made again in 5 s, byte for byte (rebuild_p1m).
# RULE FOR THE STATE, fixed 26 Dec before any run. ALL of:
#  1. "tile long PASS"; the needle (note at word 6,000) FOUND, every word, greedy.
#  2. Fork: the last 1,280 words from one state once by a tile, once by the 64-row path: keys and KV of layers 2, 8, 14, 20 and windows of layers 0-19 inside the PERMANENT limits of WAVE1.md (the program judges).
#  3. restamp and iq_far_state say WRITTEN; pn1m.ids[1,047,552-12,288 ...] is this text word for word (make checks it).
#  4. No heat stop, no fault. A miss of 1 or 2 = this state is NOT used and the tile reader is not tried again on this text; then the old reader (long.sh of clctx, three loads for 12,608 words, MEASURED long20a-c).
# NOT shown by a pass: a really read 1M text. Name in the table: "built state, tail is a novel".
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; B=$P/clctx/work/b/long11; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; far=$T/longctx/far; ST=/srv/dev-bulk/vj-ds41-swarm; tile=$T/longctx/novel/nv12k
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf); W=${1:?read, make, rebuild_p1m or score}; N=${2:---cpu}; shift; shift || true
case $W in
 read) [[ -f $B/diff && ! -s $B/diff ]] || { echo "reader is not from a commit"; exit 2; }; [[ $(cat $ST/clctx-state/tile-long8-n20k.fa-0.done) == "4 4" ]] || { echo "the float tile has not passed n20k"; exit 2; }; mkdir -p "${tile%/*}"
  cmd=(taskset -c 0-8,12-20 env VJ_CODE_VRAM=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_TILE_ARMS=fa:0 VJ_TILE_STATE=$tile VJ_TILE_FORK=1280 VJ_LONG_SEC=230 VJ_LONG_END=275 VJ_LONG_KEEP=8192
   VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin "$B/iq_tile_long" "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/nv12k")
  DRY=1 "${cmd[@]}" 2>&1 | tail -1; python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0; [ $# -gt 0 ] || { echo "route missing (coordinator only)"; exit 2; }
  until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
  VJ_LANE=${VJ_LANE:-clprefill} "$P/card.sh" "$@" -c 0,1,2 -t 300 -d "Reads 12,288 words of a novel once and keeps the state, so that drafted writing at one million words can be measured on a novel" "$N" -- "${cmd[@]}";;
 make) [[ $(cat $tile.fa-0.done) == "1 1" && $(cat $tile.fa-0.fork.done) == 1 ]] || { echo "needle or fork has not passed"; exit 1; }
  free=$(df --output=avail -B1 $far | tail -1); (( free > 945000000 )) || { echo "no room"; exit 1; }
  ./restamp $tile.fa-0.state nv12k.ids fa 0 ${tile%/*}/nv12k.state; $far/iq_far_state $ST/clctx-state/n20k.state,$P/clctx/work/long/n20k.ids ${tile%/*}/nv12k.state,$PWD/nv12k_on.ids 1047552 $far/pn1m
  python3 -I -c "import sys;a=open('$far/pn1m.ids','rb').read();b=open('nv12k_on.ids','rb').read();n=4*(1047552-12288);ok=a[n:n+4*12800]==b[:4*12800];print('tail is the novel word for word:',ok);sys.exit(not ok)";;
 rebuild_p1m) $far/iq_far_state $ST/clctx-state/n20k.state,$P/clctx/work/long/n20k.ids $ST/clrace3-state/p12k.state,$P/clrace3/work/long/p12k_on.ids 1047552 $far/p1m;;
 score) echo "FAR=$far/pn1m ../score.sh 1m stack NAME ROUTE ; FAR=$far/pn1m ../score.sh 1m old-new NAME ROUTE";;
esac
