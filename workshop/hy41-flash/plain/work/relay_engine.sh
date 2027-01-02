#!/bin/bash
# relay_engine.sh   run-ready folder: engine of hy41/plain-rows, modules and lists of draft2's eng7 plus the two new sites; then the replay program on the CPU
S=/srv/dev-bulk/builds/hy41/plain/w-rows; E=/srv/dev-bulk/builds/hy41/draft2/eng7; export OUT=/srv/dev-bulk/builds/hy41/plain/relay; export TMPDIR=/srv/dev-bulk/builds/hy41/plain CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
mkdir -p $OUT/mod $OUT/obj; cd $S; tools/hy41_build.sh gates engine || exit 1
cp -u $E/mod/*.hsaco $OUT/mod/; cp /srv/dev-bulk/builds/hy41/plain/rows/mod/site4_rows64_{duo,relay}.hsaco $OUT/mod/
(cd $OUT/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
cp $E/pack-*.txt $OUT/; for a in rows attn4; do sed 's/vj_hy41_site4_rows64\b/vj_hy41_site4_rows64_relay/g' $E/pack-$a.txt > $OUT/pack-$a-relay.txt; done
$CXX -std=c++20 -O2 -w -I. -I$OUT/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $OUT/replay_kfd.o && g++ $OUT/obj/{hy41_engine,gguf_reader}.o $OUT/replay_kfd.o -lpthread -ldl -o $OUT/replay && echo all done
