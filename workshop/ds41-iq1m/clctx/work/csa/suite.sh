#!/bin/bash
# suite.sh NEW : all bit comparisons of csa_rows against today's kernels in the private simulator copy with the right bank_mask -> rows_cpu.log
cd "$(dirname "$0")"; n=$1; rm -f s1.log s2.log
( FORMS=forms.hsaco ./simc.sh $n 6,24,20,1200; for m in 2 3 4 5 6; do for h in 24 16; do ./simc.sh $n $m,$h,60,1200; done; done; for c in 6,24,0,3000 3,24,0,3000 5,16,0,3000 2,16,0,3000 4,24,0,3000; do SKEW=1 ./simc.sh $n $c; done ) > s1.log 2>&1 &
( for m in 2 3 4 5 6; do for h in 24 16; do VISIBLE=4090 ./simc.sh $n $m,$h,512,1047920; done; done; ./simc.sh $n 6,24,250,30000; ./simc.sh $n 3,24,250,30000; for m in 2 3 4 5 6; do NOUNION=1 ./simc.sh $n $m,24,0,300; done; NOUNION=1 ./simc.sh $n 6,16,0,130 ) > s2.log 2>&1 &
wait; { echo "kernel $(sha256sum < $n.hsaco | cut -c1-12), simulator private copy with bank_mask bit i = lanes 4i to 4i+3"; cat s1.log s2.log; echo "cases $(cat s1.log s2.log | grep -c '^M=') bit-equal $(cat s1.log s2.log | grep -c '^M=.*PASS bitEq=1')"; } > rows_cpu.log; rm s1.log s2.log
