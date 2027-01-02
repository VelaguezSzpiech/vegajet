#!/bin/bash
# build c13 and the CPU tests of the kernel check; log work/cpu_kernels.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work
bash $W/build.sh c13 /srv/dev/projects/ds41-iq1m/clrace3/work/mod/m17u; echo build rc=$?
O=$(ls $W/obj/*.o | grep -v iq_prefill_decode)
for t in test_spec_kernels test_iq_p2p_chain_m6 test_iq_prefill_flow_m6 test_iq_flow_m6 test_spec_long test_iq_m6_step test_dspark_lazy_commit; do rm -f $W/tmp/$t; A=()
[ $t = test_spec_kernels ] && A=($W/mod/m17u $W/mods/body_v9 $W/mods/head_v12 ../../clmega/work/mod/m17)
nice -n19 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$t.cpp $O -o $W/tmp/$t -lpthread -ldl 2>&1 | grep -m5 -E "error|undefined"; timeout 170 $W/tmp/$t "${A[@]}" > $W/tmp/$t.out 2>&1; echo "$t rc=$? $(tail -1 $W/tmp/$t.out)"; done; echo DONE
