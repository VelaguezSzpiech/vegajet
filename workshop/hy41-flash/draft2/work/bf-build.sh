#!/bin/bash
# bf-build.sh before|after   replay program of w6 (stand-in with launch log) into draft2/bf/WHICH
O=/srv/dev-bulk/builds/hy41/draft2/bf; C=/srv/dev-bulk/builds/hy41/decode3/climb8; cd /srv/dev-bulk/builds/hy41/draft2/w6; export TMPDIR=$O/tmp; set -e
F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$C/cmake/generated -Iinclude -I/usr/include/libdrm"
timeout 900 $F -Wall -Wextra -c tools/hy41_engine.cpp -o $O/$1/hy41_engine.o
timeout 600 $F -w -c core/gguf_reader.cpp -o $O/$1/gguf_reader.o; timeout 600 $F -w -c tests/hy41_replay_kfd.cpp -o $O/$1/kfd.o
g++ $O/$1/{hy41_engine,gguf_reader,kfd}.o -lpthread -ldl -o $O/$1/replay; sha256sum $O/$1/replay; echo rc=0
