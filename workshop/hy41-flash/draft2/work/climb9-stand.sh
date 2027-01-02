#!/bin/bash
# climb9-stand.sh   replay program of eng31: engine object of the card program and the stand-in of w6
O=/srv/dev-bulk/builds/hy41/draft2/eng31; cd /srv/dev-bulk/builds/hy41/draft2/w6; export TMPDIR=$O/tmp
timeout 600 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/tmp/kfd.o && g++ $O/obj/{hy41_engine,gguf_reader}.o $O/tmp/kfd.o -lpthread -ldl -o $O/replay && echo rc=0
