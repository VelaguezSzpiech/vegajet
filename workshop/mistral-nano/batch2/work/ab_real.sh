#!/bin/bash
# real weights, one engine run per job
set -u; W=/srv/dev-bulk/builds/m5n; L=$W/batch/work; C="python3 $W/batch2/src/tests/m5n_fast_emu/lane_requests.py"
stop() { echo "STOPPED: $1"; exit 1; }
managed() { gpuq status | grep -q '"mode": "managed"'; }
run() { cd $1; managed || stop "gpuq not managed before $2"; sh $W/wins/work/gq.sh m5n-real-$2 295 bash job.sh real 2048 "$2:$3" > q2.out; cat q2.out; grep -q '^rc=0 ' q2.out || stop $2; managed || stop "gpuq not managed after $2"
  $C check $L/r_1.log $2.log > $2.check; rc=$?; echo "$2: $(tail -3 $2.check | tr '\n' ' ' | cut -c1-600)"; [ $rc = 0 ] || { grep FAIL $2.check | head -5; stop "check $2"; }; }
while pgrep -f 'batch2/work/ab.sh$' > /dev/null; do sleep 3; done
grep -q ', 0 failures' $W/batch2/work/f_all_64.check && grep -q ', 0 failures' $W/batch2/work/f_all8_64.check || stop "small model not clean"
run $W/batch2/work a_all "--lanes 4 --step-opts up-wide,down-split,router-quick"
run $L rs_3 "--lanes 4 --spec mtp --max-k 3"
run $W/batch2/work a_base2 "--lanes 4"
run $L r_8 "--lanes 8"
echo "ALL PASSED"
