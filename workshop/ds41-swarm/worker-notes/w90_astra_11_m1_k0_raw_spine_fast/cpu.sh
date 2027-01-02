#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
b=$PWD/../w87_opus_parity_and_k0/build_fix
cxx() { nice -n15 clang++ -O0 -ffunction-sections -fdata-sections -DNDEBUG -std=c++17 -DVEGAJET_CPU_ONLY=1 -DVEGAJET_VULKAN=0 -DVEGAJET_BUILD_ROCM_PATH='"/opt/rocm"' -I$PWD/src -I$PWD/src/include -I$b/generated "$@"; }
for f in vm_engine ds41_dispatch_hot vm_ds41_dispatch spec_cascade; do
 if [ ! -f tmp/$f.o ] || [ src/core/$f.cpp -nt tmp/$f.o ]; then cxx -c src/core/$f.cpp -o tmp/$f.o; fi
done
cxx src/tests/test_ds41_verify_vs_m1_parity.cpp src/core/dspark_dyn_shortlist.cpp tmp/{vm_engine,ds41_dispatch_hot,vm_ds41_dispatch,spec_cascade}.o -Wl,--gc-sections -Wl,--start-group $b/lib{vegajet_models,vegajet_core,vj_planner}.a -Wl,--end-group -lgomp -lpthread -ldl -o tmp/parity
tmp/parity
