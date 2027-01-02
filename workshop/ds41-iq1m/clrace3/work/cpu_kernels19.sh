#!/bin/bash
# build c19 and the CPU tests of the kernel check; log work/cpu_kernels19.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work
bash $W/build.sh c19 /srv/dev/projects/ds41-iq1m/clrace3/work/mod/m21; echo build rc=$?
O=$(ls $W/obj/*.o | grep -v iq_prefill_decode)
for t in test_spec_kernels test_iq_p2p_chain_m6 test_iq_prefill_flow_m6 test_iq_flow_m6 test_spec_long test_iq_m6_step test_dspark_lazy_commit test_spec_hunt; do rm -f $W/tmp/$t; A=()
[ $t = test_spec_kernels ] && A=($W/mod/m21 $W/mods/body_v9 $W/mods/head_v12 ../../clmega/work/mod/m17)
nice -n19 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$t.cpp $O -o $W/tmp/$t -lpthread -ldl 2>&1 | grep -m5 -E "error|undefined"; timeout 170 $W/tmp/$t "${A[@]}" > $W/tmp/$t.out 2>&1; echo "$t rc=$? $(tail -1 $W/tmp/$t.out)"; done
cp $W/tmp/test_spec_long $W/b/c19/ && echo copied
echo DONE
