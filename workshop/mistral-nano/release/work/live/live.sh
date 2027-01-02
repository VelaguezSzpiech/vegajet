#!/bin/bash
# live.sh [BUILD]: the final live run of the release build on the real weights, defaults only (no --step-opts): one chat, four chats, eight chats
set -u; B=/srv/dev-bulk/builds/m5n; cd $B/release/work/live; e=../${1:-r4}/vj_m5n_engine
G="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf) --devices 0,1,2 --chunk 32 --shortlist 262144"
run() { gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq is not managed"; exit 1; }
        rm -f last.rc; sh $B/wins/work/gq.sh $1 295 bash -c "cd $PWD; timeout 288 $2; echo \$? > last.rc"; [ "$(cat last.rc)" = 0 ] || { echo "STOPPED: $1"; exit 1; }; }
run m5n-timing-one "$e $G --prompts one.jsonl > one.log 2> one.err"; python3 live.py check one.log || { echo "STOPPED: one"; exit 1; }
for n in 4 8; do
  if [ $n = 4 ]; then v='raw=|mtp=;mtp;1'; else v='raw8='; fi; rm -rf l$n; mkdir l$n
  run m5n-timing-l$n "$e $G --lanes $n --prompts $B/batch/work/real_lanes.jsonl --variants '$v' --variant-dir l$n > l$n.out 2> l$n.err"
  for f in l$n/*.log; do
    python3 $B/release/src/tests/m5n_fast_emu/lane_requests.py check $B/batch/work/r_1.log $f | tail -3; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOPPED: $f"; exit 1; }
    grep VJ_M5N_LANES $f | python3 -c "
import sys,json
d=json.loads(sys.stdin.read().split(' ',1)[1]); print('$f: %d chats, %.1f tok/s in all, %.1f each, median ms by rows %s, drafts %d/%d, peak %.0f C'%(d['lanes'],d['tok_s'],d['tok_s_per_lane'],d['median_ms_by_rows'],d['accepted'],d['drafted'],d['peak_junction_c']))"
  done; done
echo "LIVE DONE"
