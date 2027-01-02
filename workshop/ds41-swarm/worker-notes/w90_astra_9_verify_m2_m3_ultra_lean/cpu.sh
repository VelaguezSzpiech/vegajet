#!/bin/bash
set -eu
export TMPDIR=$PWD
cd src
cxx=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++
testcpu() {
 local name=test_ds41_$1
 shift
 nice -n 15 "$cxx" -std=c++17 -I. -O1 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections tests/$name.cpp "$@" -o ../$name
 ../$name
}
testcpu verify_ultra_cpu
testcpu verify_lean_m2_cpu core/ds41_dispatch_hot.cpp core/spec_cascade.cpp core/vm_ds41_dispatch.cpp core/vm_lower_ds41.cpp
testcpu verify_macro_fused_cpu
testcpu verify_macro_fuse_cpu
testcpu flat_fuse_cpu
testcpu verify_wob_ar_v6_cpu
