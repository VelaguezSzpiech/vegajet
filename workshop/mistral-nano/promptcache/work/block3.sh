#!/bin/bash
# block3.sh BUILD: last tests of the fixed build. small: server with 4 chats and 1 chat, cache check, variants raw then mtp; real: server with 4 chats
B=/srv/dev-bulk/builds/m5n; W=$B/promptcache/work; cd $W; b=${1:?build}
run() { gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq is not managed"; exit 1; }
        rm -f $W/last.rc; sh $B/wins/work/gq.sh $1 $2 bash -c "cd $W; ${*:3}; echo \$? > $W/last.rc"
        [ "$(cat $W/last.rc 2>/dev/null)" = 0 ] || { echo "STOPPED: $1"; exit 1; }; }
if [ "${2:-}" != real ]; then
run m5n-stop-small 120 python3 $W/stop_card.py $b
run m5n-serve-small4 200 python3 $W/serve_card.py small $b 4
run m5n-serve-small1 200 python3 $W/serve_card.py small $b 1
run m5n-cache-tight 295 "CACHE=64 bash $W/chk.sh small $b"
[ "$(grep -c 'cache-check.*PASS' chk_small.log)" = 28 ] || { echo "STOPPED: small cache with evictions"; exit 1; }
run m5n-cache-small 295 bash $W/chk.sh small $b
[ "$(grep -c 'cache-check.*PASS' chk_small.log)" = 28 ] || { echo "STOPPED: cache small"; exit 1; }
mkdir -p v; run m5n-var-small 120 "timeout 110 ./$b/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --lanes 3 --prompt-cache 4096 --prompts lanes_v.jsonl --variants 'raw=;off|mtp=;mtp;1|old=none;off' --variant-dir v > v/all.log 2> v/all.err"
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 - <<'P' || { echo "STOPPED: variants"; exit 1; }
import sys,os; from results import *
Q=jobs('lanes_v.jsonl')
if os.path.exists('got_var_small.jsonl'): os.remove('got_var_small.jsonl')
for n in ('raw','mtp','old','raw_again'):
    R=load(f'v/{n}.log',[q['id'] for q in Q]); last=list(R.values())[-1]['lane']; print(n,'last on lane',last)
    if not last: sys.exit('variant '+n+': last lane 0')
    got('got_var_small.jsonl',Q,R,pre=n+'/')
P
run m5n-ref-small 295 python3 $W/ref.py small $b got_serve_small_4.jsonl got_serve_small_1.jsonl got_chk_small.jsonl got_chk_small_tight.jsonl got_lanes_small.jsonl got_var_small.jsonl
cd $B/batch2/work
run m5n-prefill-small 200 "cd $B/batch2/work; bash pre.sh small ../../promptcache/work/$b"
python3 pre.py check pre_small.log || { echo "STOPPED: prefill small"; exit 1; }
echo "SMALL DONE"
fi
[ "${2:-}" = small ] && exit 0
cd $B/batch2/work
run m5n-timing-prefill 299 "cd $B/batch2/work; bash pre.sh real ../../promptcache/work/$b"
python3 pre.py check pre_real.log || { echo "STOPPED: prefill real"; exit 1; }
cd $W
run m5n-timing-serve4 299 python3 $W/serve_card.py real $b 4
run m5n-cache-real 299 bash $W/chk.sh real $b
[ "$(grep -c 'cache-check.*PASS' chk_real.log)" = 14 ] || { echo "STOPPED: cache real"; exit 1; }
run m5n-ref-real 299 python3 $W/ref.py real $b got_serve_real_4.jsonl got_chk_real.jsonl
echo "BLOCK DONE"
