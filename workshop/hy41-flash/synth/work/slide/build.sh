#!/bin/bash
cd /srv/dev/projects/hy41-flash/synth/src; T=/srv/dev-bulk/builds/hy41/synth/real26; export TMPDIR=$T
g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. -I$T/cmake/generated -Iinclude -I/usr/include/libdrm -c ../work/slide/fake_kfd.cpp -o $T/fake.o &&
g++ $T/es.o $T/fake.o $(ls $T/obj/*.o | grep -vE 'hy41_engine|kfd_runtime') -o $T/replay -lpthread -ldl && echo built replay
