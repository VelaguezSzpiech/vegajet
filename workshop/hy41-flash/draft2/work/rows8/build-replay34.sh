#!/bin/bash
# build-replay34.sh: stand-in replay of eng34 (w9). CPU only, heavy.sh with timeout.
B=/srv/dev-bulk/builds/hy41/draft2; O=$B/eng34; cd $B/w9 || exit 1; export TMPDIR=$O/tmp
timeout 600 /srv/dev/projects/hy41-flash/heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/tmp/kfd.o || exit 1
g++ $O/obj/{hy41_engine,gguf_reader}.o $O/tmp/kfd.o -lpthread -ldl -o $O/replay && sha256sum $O/replay && echo rc=0
