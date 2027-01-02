#!/bin/bash
cd /srv/dev/projects/hy41-flash/synth/src; T=/srv/dev-bulk/builds/hy41/synth/real26; export TMPDIR=$T
g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -DVJ_CPU_STANDIN -I. -I$T/cmake/generated -Iinclude -I/usr/include/libdrm -c tools/hy41_engine.cpp -o $T/es.o && echo engine object
