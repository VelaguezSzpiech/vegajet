#!/bin/bash
# pre_far_test.sh   build and run the CPU test of the multi-row store and the batched far kernels
cd /srv/dev/projects/hy41-flash/spc/src; O=/srv/dev-bulk/builds/hy41/s1227b/spc; export TMPDIR=$O/tmp
rm -f $O/emu_pre; ../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -o $O/emu_pre tests/test_hy41_pre_far.cpp -pthread -Wno-everything 2>&1 | grep -E 'error' | head; timeout 170 nice $O/emu_pre; echo rc=$?
