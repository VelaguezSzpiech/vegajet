#!/bin/bash
# build c18 and the CPU tests of the kernel check; log work/cpu_kernels17.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work
bash $W/build.sh c18 /srv/dev/projects/ds41-iq1m/clrace3/work/mod/m20dt; echo build rc=$?
O=$(ls $W/obj/*.o | grep -v iq_prefill_decode)
for t in test_spec_kernels test_iq_p2p_chain_m6 test_iq_prefill_flow_m6 test_iq_flow_m6 test_spec_long test_iq_m6_step test_dspark_lazy_commit test_spec_hunt; do rm -f $W/tmp/$t; A=()
[ $t = test_spec_kernels ] && A=($W/mod/m20dt $W/mods/body_v9 $W/mods/head_v12 ../../clmega/work/mod/m17)
nice -n19 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$t.cpp $O -o $W/tmp/$t -lpthread -ldl 2>&1 | grep -m5 -E "error|undefined"; timeout 170 $W/tmp/$t "${A[@]}" > $W/tmp/$t.out 2>&1; echo "$t rc=$? $(tail -1 $W/tmp/$t.out)"; done
cp $W/tmp/test_spec_long $W/b/c18/ && echo copied
bash $W/list_build.sh 2>&1 | grep -E "error|undefined"; python3 -I tests/path_check.py --selftest
for v in "12498 0x2000df597ffa 1" "12499 0x2000df597ffa 1" "12498 0x20005f5b5ffa 6"; do set -- $v; for b in 0 $((1<<60)); do n=$1.$3.$([ $b = 0 ] && echo off || echo on); echo "== $n"; N=1 bash $W/list.sh $1 $3 $(($2|b)) $n; python3 -I tests/path_check.py $W/tmp/lo/$n.tsv | tail -1; done; python3 -I ../../clctx/src/tests/same_math.py $W/tmp/lo/$1.$3.off.tsv.buf $W/tmp/lo/$1.$3.on.tsv.buf | tail -1; done; echo DONE
echo DONE
