#!/bin/bash
B=/srv/dev-bulk/builds/hy41/draft2; O=$B/eng34; cd $B/w9 || exit 1; export TMPDIR=$O/tmp
F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
timeout 900 /srv/dev/projects/hy41-flash/heavy.sh $F -w -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o || exit 1
g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl || exit 1; sha256sum $O/hy41_engine; echo rc=0
