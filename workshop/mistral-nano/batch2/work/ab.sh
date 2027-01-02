#!/bin/bash
# A/B of the faster 4-row step; stops at the first failed job, hold or check
set -u; W=/srv/dev-bulk/builds/m5n; cd $W/batch2/work; L=$W/batch/work; C="python3 ../src/tests/m5n_fast_emu/lane_requests.py"
stop() { echo "STOPPED: $1"; exit 1; }
managed() { gpuq status | grep -q '"mode": "managed"'; }
q() { managed || stop "gpuq not managed before $1"; sh $W/wins/work/gq.sh "$@" > q.out; cat q.out; grep -q '^rc=0 ' q.out || stop "$1"; managed || stop "gpuq not managed after $1"; }
chk() { $C check $L/$1.log $2.log > $2.check; rc=$?; echo "$2: $(tail -2 $2.check | tr '\n' ' ' | cut -c1-330)"; [ $rc = 0 ] || { grep FAIL $2.check | head -5; stop "check $2"; }; }
A=up-wide,down-split,router-quick
for k in 2048 64; do
  q m5n-fast-ids$k 295 bash job.sh small $k "f_up_$k:--lanes 4 --step-opts up-wide" "f_down_$k:--lanes 4 --step-opts down-split" "f_rt_$k:--lanes 4 --step-opts router-quick" "f_all_$k:--lanes 4 --step-opts $A" "f_all8_$k:--lanes 8 --step-opts $A"
  for n in up down rt all all8; do chk l_raw_$k f_${n}_$k; done
done
q m5n-fast-ab1 290 bash job.sh real 2048 "a_base:--lanes 4" "a_all:--lanes 4 --step-opts $A"; chk r_1 a_base; chk r_1 a_all
q m5n-fast-ab2 290 bash job.sh real 2048 "a_up:--lanes 4 --step-opts up-wide" "a_down:--lanes 4 --step-opts down-split"; chk r_1 a_up; chk r_1 a_down
q m5n-fast-ab3 290 bash job.sh real 2048 "a_rt:--lanes 4 --step-opts router-quick" "a_base2:--lanes 4"; chk r_1 a_rt; chk r_1 a_base2
q m5n-fast-rg1 290 bash job.sh real 2048 "g_1:--lanes 4 --fast-rg 1,1,1,2" "g_4:--lanes 4 --fast-rg 4,4,4,2"; chk r_1 g_1; chk r_1 g_4
q m5n-fast-rg2 290 bash job.sh real 2048 "g_h1:--lanes 4 --fast-rg 2,2,2,1" "g_h4:--lanes 4 --fast-rg 2,2,2,4"; chk r_1 g_h1; chk r_1 g_h4
q m5n-fast-prof 290 bash job.sh real 2048 "p_base:--lanes 4 --profile" "p_all:--lanes 4 --profile --step-opts $A"
echo "ALL PASSED"
