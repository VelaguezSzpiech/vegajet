#!/bin/bash
set -eu
cd /srv/dev/projects/ds41-iq1m/clmega/src
G=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
O=../work/obj; T=../work/tmp
for t in m6_step prefill_m6 p2p_chain_m6 prefill_flow_m6 kernarg_check; do
 nice -n 15 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I../work/gbuild/generated -I$G/src -I$G/include -no-pie tests/test_iq_$t.cpp $(ls $O/*.o | grep -v 'iq_prefill_decode\|kfd_runtime\|kfd_backend') ../work/t/ggml.o -Wl,--gc-sections -lpthread -ldl -lm -o $T/$t
 $T/$t
 if [[ $t == p2p_chain_m6 ]]; then $T/$t --planar-q1-guard; fi
 if [[ $t == prefill_flow_m6 ]]; then VJ_FLOW_OPT=0x1ffcfff $T/$t; fi
done
