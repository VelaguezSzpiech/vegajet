#!/bin/bash
# one-build.sh   engine, replay stand-in and wait test with @oneplain (w-early) into decode3/climb8; modules of decode3/walk8 (no new module), lists of walk8 plus k-exp.txt and k-one.txt
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/climb8; S=/srv/dev-bulk/builds/hy41/decode3/walk8; W=$R/decode3/work/verify; cd /srv/dev-bulk/builds/hy41/decode3/w-early; mkdir -p $O/obj $O/tmp $O/mod; export TMPDIR=$O/tmp
cp -rn $S/cmake $O/; cp -fL $S/mod/* $O/mod/; cp -f $S/*.txt $O/; cp -f /srv/dev-bulk/builds/hy41/decode3/verify/k-en3-rt-exp.txt $O/k-exp.txt; python3 -B $W/list-one.py $O/k-exp.txt $O/v-gu53.txt $O/k-one.txt || exit 1
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$O $R/heavy.sh timeout 1200 tools/hy41_build.sh gates engine; echo "engine rc=$?"
$R/heavy.sh timeout 500 $CXX -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o && g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay; echo "replay rc=$?"
echo END
