#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
cxx() { nice -n15 clang++ -O2 -ffp-contract=off -std=c++17 -DVEGAJET_CPU_ONLY=1 -Isrc -Isrc/include -ffunction-sections -fdata-sections -Wl,--gc-sections "$@"; }
cxx -DVJ_M1_ORACLE_ONLY src/tests/test_ds41_verify_lean_m2_cpu.cpp -o tmp/oracle
tmp/oracle
cxx src/tests/test_ds41_verify_router_v3.cpp -o tmp/router
tmp/router
b=$PWD/../w87_opus_parity_and_k0/build_fix
cxx src/tests/test_ds41_verify_ar_v5_cpu.cpp tmp/{ds41_dispatch_hot,vm_ds41_dispatch}.o -Wl,--start-group $b/lib{vegajet_models,vegajet_core,vj_planner}.a -Wl,--end-group -lgomp -lpthread -ldl -o tmp/ar
tmp/ar
cxx src/tests/test_spec_cascade.cpp tmp/spec_cascade.o src/core/suffix_trie.cpp -o tmp/gov
tmp/gov
