#!/bin/bash
# real weights, one engine run per job
set -u; W=/srv/dev-bulk/builds/m5n; L=$W/batch/work; C="python3 $W/batch2/src/tests/m5n_fast_emu/lane_requests.py"
stop() { echo "STOPPED: $1"; exit 1; }
managed() { gpuq status | grep -q '"mode": "managed"'; }
run() { cd $1; managed || stop "gpuq not managed before $2"; sh $W/wins/work/gq.sh m5n-real-$2 295 bash job.sh real 2048 "$2:$3" > q3.out; cat q3.out; grep -q '^rc=0 ' q3.out || stop $2; managed || stop "gpuq not managed after $2"
  $C check $L/r_1.log $2.log > $2.check; rc=$?; echo "$2: $(tail -3 $2.check | tr '\n' ' ' | cut -c1-600)"; [ $rc = 0 ] || { grep FAIL $2.check | head -5; stop "check $2"; }; }
run $W/batch2/work a_upr "--lanes 4 --step-opts up-wide,router-quick"
