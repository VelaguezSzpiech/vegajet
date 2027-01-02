#!/bin/bash
# pf.sh MASK...: builds and runs the 40-layer engine test on the CPU
cd /srv/dev/projects/ds41-iq1m/clmega/src; W=../work; G=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml; export TMPDIR=$PWD/$W/tmp; OB=$(ls $W/obj/*.o | grep -v 'iq_prefill_decode\|kfd_runtime\|kfd_backend')
taskset -c 0-8,12-20 nice -n19 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I$W/gbuild/generated -I$G/src -I$G/include -no-pie tests/test_iq_prefill_flow_m6.cpp $OB $W/t/ggml.o -Wl,--gc-sections -lpthread -ldl -lm -o $W/t/prefill_flow_m6 2>&1 | grep -m4 error
for o in "$@"; do VJ_FLOW_OPT=$o timeout 200 $W/t/prefill_flow_m6 > $W/t/pf_$o.log 2>&1; echo "$o rc=$?"; grep -iE "one token|DOWN_ROWS|assert" $W/t/pf_$o.log | cut -c1-250; done
