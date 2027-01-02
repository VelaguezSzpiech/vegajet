#!/bin/bash
set -eu
export TMPDIR=$PWD/build
g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -fno-strict-aliasing -DHY41_EMU -DHY41_EMU_THREADS=6 -Wno-attributes -Isource -Isource/include build/{test_indep_attn,serial}.cpp -pthread -o build/test_indep_attn
env -u VJ_HY41_INDEP_ATTN build/test_indep_attn
VJ_HY41_INDEP_ATTN=1 build/test_indep_attn
