#!/bin/bash
# ct.sh TEST...  builds and runs CPU tests of my tree against the cached engine objects
cd /srv/dev/projects/ds41-iq1m/clstate/src; W=$PWD/../work; export TMPDIR=$W/tmp
for t in "$@"; do nice g++ -std=c++17 -O1 -fopenmp -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$t.cpp $(ls $W/obj/*.o | grep -v iq_prefill_decode) -o $W/b/$t -lpthread -ldl 2>&1 | grep -E "error|undefined" | head -8; (cd $W/b; timeout 300 ./$t > $W/tmp/$t.log 2>&1; echo "$t rc=$?"; tail -3 $W/tmp/$t.log | cut -c1-250); done
