#!/bin/bash
# block3.sh BUILD: last tests of the fixed build. small: server with 4 chats and 1 chat, cache check, variants raw then mtp; real: server with 4 chats
B=/srv/dev-bulk/builds/m5n/release/work/audit12; W=$B/promptcache/work; cd $W; b=${1:?build}
run() { gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq is not managed"; exit 1; }
        rm -f $W/last.rc; sh $B/wins/work/gq.sh $1 $2 bash -c "cd $W; ${*:3}; echo \$? > $W/last.rc"
        [ "$(cat $W/last.rc 2>/dev/null)" = 0 ] || { echo "STOPPED: $1"; exit 1; }; }
run m5n-stop-small 120 python3 $W/stop_card.py $b
run m5n-serve-small4 200 python3 $W/serve_card.py small $b 4
run m5n-serve-small1 200 python3 $W/serve_card.py small $b 1
run m5n-cache-tight 295 "CACHE=64 bash $W/chk.sh small $b"
[ "$(grep -c 'cache-check.*PASS' chk_small.log)" = 28 ] || { echo "STOPPED: small cache with evictions"; exit 1; }
run m5n-cache-small 295 bash $W/chk.sh small $b
[ "$(grep -c 'cache-check.*PASS' chk_small.log)" = 28 ] || { echo "STOPPED: cache small"; exit 1; }
mkdir -p v; run m5n-var-small 120 "timeout 110 ./$b/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --lanes 3 --prompt-cache 4096 --prompts lanes_v.jsonl --variants 'raw=;off|mtp=;mtp;1|old=none;off' --variant-dir v > v/all.log 2> v/all.err"
python3 - <<'P' || { echo "STOPPED: variants"; exit 1; }
import json,sys
out=open('got_var_small.jsonl','w'); Q=[json.loads(l) for l in open('lanes_v.jsonl')]
for n in ('raw','mtp','old','raw_again'):
    R=[json.loads(l.split(' ',1)[1]) for l in open(f'v/{n}.log') if l.startswith('VJ_M5N_RESULT')]; by={d['id']:d for d in R}
    print(n,len(R),'results, last on lane',R[-1]['lane'])
    if len(R)!=len(Q) or not R[-1]['lane']: sys.exit('variant '+n+': results missing or last lane 0')
    for q in Q: out.write(json.dumps({'id':n+'/'+q['id'],'ids':q['ids'],'max_new':q['max_new'],'eos':None,'got':by[q['id']]['ids']})+'\n')
P
run m5n-ref-small 295 python3 $W/ref.py small $b got_serve_small_4.jsonl got_serve_small_1.jsonl got_chk_small.jsonl got_lanes_small.jsonl got_var_small.jsonl
cd $B/batch2/work
run m5n-prefill-small 200 "cd $B/batch2/work; bash pre.sh small ../../promptcache/work/$b"
python3 pre.py check pre_small.log 30 && true || { echo "STOPPED: prefill small"; exit 1; }
[ "$2" = small ] && { echo "SMALL DONE"; exit 0; }
# the 280 s limit may cut the last prompts off: then the check decides, not the exit code
run m5n-timing-prefill 299 "cd $B/batch2/work; bash pre.sh real ../../promptcache/work/$b; r=\$?; [ \$r = 0 ] || [ \$r = 124 ]"
python3 pre.py check pre_real.log 25 && true || { echo "STOPPED: prefill real"; exit 1; }
cd $W
run m5n-timing-serve4 299 python3 $W/serve_card.py real $b 4
run m5n-cache-real 299 bash $W/chk.sh real $b
[ "$(grep -c 'cache-check.*PASS' chk_real.log)" = 14 ] || { echo "STOPPED: cache real"; exit 1; }
run m5n-ref-real 299 python3 $W/ref.py real $b got_serve_real_4.jsonl got_chk_real.jsonl
echo "BLOCK DONE"
