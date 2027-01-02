#!/bin/bash
# list_build.sh : tests/test_iq_step_list.cpp with the real engine and backend on a stand-in device -> work/tmp/lo/list (after build.sh)
set -e; cd "$(dirname "$0")/../src"; W=$PWD/../work; export TMPDIR=$W/tmp; o=$W/tmp/lo; mkdir -p $o
I="-I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; run="taskset -c 0-8,12-20 nice -n19"
$run g++ -std=c++17 -O1 -g -fopenmp $I -c core/ds41_iq1m_kfd_backend.cpp -o $o/backend.o &
$run g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $I -c tests/test_iq_step_list.cpp -o $o/test.o & wait %1; wait %2
rm -f $o/rest.a; ar rcs $o/rest.a $(ls $W/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|kfd_backend")
g++ -fopenmp $o/test.o $o/backend.o $o/rest.a -lpthread -ldl -o $o/list
