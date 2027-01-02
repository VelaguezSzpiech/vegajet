#!/bin/bash
# draft4/ = draft2/ with a new tool only (pr4/, iq1m/clprefill-longstate): same modules, same core objects; only iq_prefill_decode is compiled again
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pr4; D=$T/draft4; export TMPDIR=$T/tmp
git -C $S diff --quiet 87b58f8a HEAD -- core ops include planner models cmake || { echo "engine changed, build all"; exit 1; }
mkdir -p $D/obj $D/t; cp -a $T/draft2/mod $T/draft2/gate $D/; for f in $T/draft2/obj/*.o; do case $f in *iq_prefill_decode.o) ;; *) cp -a $f $D/obj/;; esac; done
I="-I$T/gbuild-pr2/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
eval "$(grep -o 'VJ_[A-Z_]*FLAGS=.*' $T/build2.sh | head -1)"
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $X $I -c $S/tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff; (cd $D/mod && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done) | cmp - $D/mod/SHA256SUMS; echo BUILT
