#!/bin/bash
# cputest.sh TEST...: compile and run one-file CPU tests of clattn/src
S=/srv/dev/projects/ds41-iq1m/clattn/src; W=$S/../work; export TMPDIR=$W/tmp
for t in "$@"; do systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 g++ -std=c++17 -O1 -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -o $W/tmp/$t $S/tests/$t.cpp -lpthread 2>$W/tmp/$t.err && $W/tmp/$t | tail -2 && echo "$t rc=0" || { echo "$t FAILED"; grep -m5 "error\|undefined" $W/tmp/$t.err; }; done
