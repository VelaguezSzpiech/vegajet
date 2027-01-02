#!/bin/bash
# far_test.sh   build and run the CPU test of the packed far cache
cd /srv/dev/projects/hy41-flash/prod/src; O=/srv/dev-bulk/builds/hy41/prod; export TMPDIR=$O/tmp
../../light.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_EMU_ONE_THREAD -Itests/hy41_hip_emu -I. -o $O/emu_far tests/test_hy41_far.cpp -pthread -Wno-everything 2>&1 | grep -E 'error' | head; timeout 110 nice $O/emu_far; echo rc=$?
