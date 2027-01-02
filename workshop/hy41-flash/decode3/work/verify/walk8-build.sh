#!/bin/bash
# walk8-build.sh   engine, replay stand-in and list tests of @walk8 from w-early into decode3/walk8 (modules and lists of split9/engrt, no new module)
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/walk8; S=/srv/dev-bulk/builds/hy41/split9/engrt; W=$R/decode3/work/verify; cd /srv/dev-bulk/builds/hy41/decode3/w-early; mkdir -p $O/obj $O/tmp $O/mod; export TMPDIR=$O/tmp
cp -rn $S/cmake $O/; cp -fL $S/mod/* $O/mod/; cp -f $S/*.txt $O/
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$O $R/heavy.sh timeout 1200 tools/hy41_build.sh gates engine; echo "engine rc=$?"
$R/heavy.sh timeout 500 $CXX -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o && g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay; echo "replay rc=$?"
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
for t in rows_step rows_wait; do $R/heavy.sh timeout 500 $CXX -std=c++20 -O1 -w -I. tests/test_hy41_$t.cpp -o $O/$t; for a in $A $A+downsl; do for w in "" 1; do (export WALK8=$w; [ -n "$w" ] || unset WALK8; $R/light.sh timeout 900 $O/$t $a < $S/limits > $W/walk8-$t-${a##*+}-${w:-0}.log 2>&1; echo "$t ${a##*+} walk8=${w:-0} rc=$?"; tail -1 $W/walk8-$t-${a##*+}-${w:-0}.log | cut -c1-200); done; done; done
echo END
