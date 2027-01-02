#!/bin/bash
# audit_rec_build.sh NAME TEST.cpp [OVERLAY_DIR] : a test of st-trace (21469dd9) in my own folder; files in OVERLAY_DIR stand before those of the tree (planted faults)
D=/srv/dev-bulk/builds/ds41-iq1m-clrace3/recaudit; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=/srv/dev-bulk/builds/ds41-iq1m-clprefill/st-trace; export TMPDIR=$D/tmp; cd $S
O=$(ls /srv/dev-bulk/builds/ds41-iq1m-clprefill/rec1/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill')
nice -n19 taskset -c 0-8,12-20 g++ -std=c++17 -O1 -fopenmp -w -fno-access-control ${3:+-I$3 -I$3/tools} -I$T/gbuild-ship/generated -I. -Iinclude -Itools -Itests -I/usr/include/libdrm $2 $O -o $D/$1 -lpthread -ldl
