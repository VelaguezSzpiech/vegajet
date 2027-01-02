#!/bin/bash
# cpu_tests.sh  all CPU tests of the step for switches off, all on, and the newest ones
cd /srv/dev/projects/ds41-iq1m/clrace5/src; export TMPDIR=$PWD/../work/tmp; T=../work/t; O=../work/obj; G=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
OB=$(ls $O/*.o | grep -v 'iq_prefill_decode\|kfd_runtime\|kfd_backend')
for t in flow_m6 p2p_chain_m6 m6_step prefill_flow_m6 prefill_m6 index_m6 csa_m6 head_row1 gu_row1_q1 bf16_m6 dense_m6 dense_row1 ; do
 nice g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I../work/gbuild/generated -I$G/src -I$G/include -no-pie tests/test_iq_$t.cpp $OB $T/ggml.o -Wl,--gc-sections -lpthread -ldl -lm -o $T/$t 2>$T/$t.err || { echo "BUILD FAIL $t"; grep -m2 'error\|undefined' $T/$t.err | cut -c1-200; continue; }
 for o in ${OPTS:-none 0x1ffffff 0x1c00000}; do VJ_FLOW_OPT=$o timeout 250 $T/$t >$T/$t.log 2>&1; r=$?; echo -n "$t $o rc=$r; "; [ $r = 0 ] || tail -1 $T/$t.log | cut -c1-200; done; echo; done
/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++17 -O1 -mfma -ffp-contract=off -Itests/simt -I. -Iinclude tests/test_iq_state_m6.cpp -o $T/state 2>&1 | grep -m2 error; timeout ${STATE_SEC:-200} $T/state > $T/state.log 2>&1; echo "state rc=$?"; tail -1 $T/state.log | cut -c1-200
