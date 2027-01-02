#!/bin/bash
# Compile check of iq1m/clprefill-sametext-slots (st-slots/): the tool object only, no link; the tool for a run is built by clrace3.
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; cd $T/st-slots; export TMPDIR=$T/tmp; mkdir -p $T/draft7s
g++ -std=c++17 -O1 -DNDEBUG -fopenmp -I$T/gbuild-pr2/generated -I. -Iinclude -Itools -I/usr/include/libdrm -c tools/iq_prefill_decode.cpp -o $T/draft7s/iq_prefill_decode.o
git rev-parse HEAD > $T/draft7s/commit; echo COMPILED
