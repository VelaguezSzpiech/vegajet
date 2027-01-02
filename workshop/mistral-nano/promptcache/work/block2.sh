#!/bin/bash
# my next block: faster prefill (t16) and the prompt cache, small model first
B=/srv/dev-bulk/builds/m5n; G="sh $B/wins/work/gq.sh"
ok() { gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq is not managed"; exit 1; }; }
ok; $G m5n-prefill-small 200 bash $B/batch2/work/pre.sh small c3
python3 $B/batch2/work/pre.py check $B/batch2/work/pre_small.log || { tail -3 $B/batch2/work/pre_small.err; echo "STOPPED: prefill small"; exit 1; }
ok; $G m5n-cache-small 295 bash $B/promptcache/work/chk.sh small c3
cd $B/promptcache/work; [ $(grep -c 'cache-check.*PASS' chk_small.log) = 28 ] && ! grep -q FAIL chk_small.log || { tail -3 chk_small.err; echo "STOPPED: cache small"; exit 1; }
ok; $G m5n-prefill-real 295 bash $B/batch2/work/pre.sh real c3; date +%T
python3 $B/batch2/work/pre.py check $B/batch2/work/pre_real.log || { tail -3 $B/batch2/work/pre_real.err; echo "STOPPED: prefill real"; exit 1; }
ok; $G m5n-cache-real 295 bash $B/promptcache/work/chk.sh real c3; date +%T
echo "BLOCK DONE"
