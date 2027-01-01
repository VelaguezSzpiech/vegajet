#!/bin/bash
# pf.sh MASK...: 40-layer engine test on the CPU with the clprose sources (objects from build.sh)
cd /srv/dev/projects/ds41-iq1m/clprose/src; W=../work; G=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml; export TMPDIR=$PWD/$W/tmp; mkdir -p $W/t
OB=$(ls $W/obj/*.o | grep -v 'iq_prefill_decode\|kfd_runtime\|kfd_backend')
g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I$W/gbuild/generated -I$G/src -I$G/include -no-pie tests/test_iq_prefill_flow_m6.cpp $OB ../../clmega/work/t/ggml.o -Wl,--gc-sections -lpthread -ldl -lm -o $W/t/prefill_flow_m6 2>&1 | grep -m8 "error\|undefined"
for o in "$@"; do VJ_FLOW_OPT=$o timeout 400 $W/t/prefill_flow_m6 > $W/t/pf_$o.log 2>&1; echo "$o rc=$?"; grep -iE "rows [2-5]|one token|assert|PASS switch|all.*pass" $W/t/pf_$o.log | cut -c1-250; done
