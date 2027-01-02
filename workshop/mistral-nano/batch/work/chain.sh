#!/bin/bash
# four-chat card tests; stops at the first failed job, hold or check
set -u; W=/srv/dev-bulk/builds/m5n; cd $W/batch/work; C="python3 ../src/tests/m5n_fast_emu/lane_requests.py"
stop() { echo "STOPPED: $1"; exit 1; }
managed() { gpuq status | grep -q '"mode": "managed"'; }
q() { managed || stop "gpuq not managed before $1"; sh $W/wins/work/gq.sh "$@" > q.out; cat q.out; grep -q '^rc=0 ' q.out || stop "$1"; managed || stop "gpuq not managed after $1"; }
chk() { $C check $1.log $2.log ${3:-} > $2.check; rc=$?; echo "$2: $(tail -2 $2.check | tr '\n' ' ')"; [ $rc = 0 ] || { grep FAIL $2.check | head -5; stop "check $2"; }; }
while pgrep -f 'work/go1.sh$' > /dev/null; do sleep 4; done
rm -f l_*.log l_*.check r_*.log r_*.check s_*.log s_*.check st_*.log st_*.check rs_*
for k in 2048 64; do
  q m5n-lanes-small$k 295 bash job.sh small $k l_raw_$k: "l_2_$k:--lanes 2" "l_4_$k:--lanes 4" "l_5_$k:--lanes 5" "l_8_$k:--lanes 8"
  for n in 2 4 5 8; do chk l_raw_$k l_${n}_$k; done
done
eos=$($C eos l_raw_64.log) || stop eos
q m5n-lanes-eos 90 bash job.sh small 64 "l_eos:--lanes 4 --eos $eos"; chk l_raw_64 l_eos $eos
q m5n-lanes-real 290 bash job.sh real 2048 r_1: "r_4:--lanes 4"; chk r_1 r_4
for k in 2048 64; do
  q m5n-lanes-mtp$k 295 bash job.sh small $k "s_2_$k:--lanes 2 --spec mtp --draft-check" "s_3_$k:--lanes 3 --spec mtp --draft-check" "s_4_$k:--lanes 4 --spec mtp --draft-check" \
    "st_2_$k:--lanes 2 --spec mtp --draft-test" "st_3_$k:--lanes 3 --spec mtp --draft-test" "st_4_$k:--lanes 4 --spec mtp --draft-test"
  for n in 2 3 4; do chk l_raw_$k s_${n}_$k; chk l_raw_$k st_${n}_$k; done
done
q m5n-lanes-mtp-eos 90 bash job.sh small 64 "st_eos:--lanes 4 --spec mtp --draft-test --eos $eos"; chk l_raw_64 st_eos $eos
q m5n-lanes-mtp-real 290 bash job.sh real 2048 "rs_1:--lanes 4 --spec mtp --max-k 1" "rs_3:--lanes 4 --spec mtp --max-k 3"; chk r_1 rs_1; chk r_1 rs_3
q m5n-lanes-real8 200 bash job.sh real 2048 "r_8:--lanes 8"; chk r_1 r_8
echo "ALL PASSED"
