#!/bin/bash
# after the first sweep: price 7 for the measured kernels, and the new form (whole lines) at every row count and shape
cd "$(dirname "$0")"; while pgrep -f "dq/cmp .*vj_ds41_iq1m_dense_p8.hsaco" >/dev/null || [ ! -s o/y0.62.json ]; do sleep 5; done
for m in 5 6; do for s in 0 1 2; do PART_FILL=7 ./runp.sh y7.$m$s $m $s $([ $s = 0 ] && echo 0 || echo 1); done; done
for m in 5 6 4; do for s in 0 1 2 4 5 6; do h=1; [[ $s == 0 || $s == 6 ]] && h=0; systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env PART_FILL=7 SIM_WORKERS=3 SUMMARY=$PWD/o/n7.$m$s.json $PWD/sim2/forecast $PWD/cmp $PWD/../pre49/mod/vj_ds41_iq1m_dense_m6_f32.hsaco $m $s $PWD/o/pf.hsaco:0:$h 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-140; done; done; echo SWEPT
