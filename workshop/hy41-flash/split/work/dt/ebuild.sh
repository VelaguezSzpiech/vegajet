#!/bin/bash
# ebuild.sh   engine, unit tests and replay stand-in of @downrt from split9/wk into split9/engrt
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/engrt; W=$R/split/work/dt; cd /srv/dev-bulk/builds/hy41/split9/wk; export TMPDIR=$O
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
OUT=$O $R/heavy.sh timeout 1200 tools/hy41_build.sh gates engine; echo "engine rc=$?"
$R/heavy.sh timeout 500 $CXX -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o && g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay; echo "replay rc=$?"
g++ -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $O/obj/{hsaco_gate,grid_planner}.o -lpthread -o $O/hsaco_gate && for f in 23 21 18; do $O/hsaco_gate $O/mod/vj_hy41_down_rt_$f.hsaco; done; echo "gate rc=$?"
python3 -B tools/hy41_wait_resources.py $O/mod > $O/limits; echo "limits rc=$?"
for t in rows_step rows_wait; do $R/heavy.sh timeout 500 $CXX -std=c++20 -O1 -w -I. tests/test_hy41_$t.cpp -o $O/$t; for a in $A $A+downsl; do $R/heavy.sh timeout 900 $O/$t $a < $O/limits > $W/$t-${a##*+}.log 2>&1; echo "$t ${a##*+} rc=$?"; tail -2 $W/$t-${a##*+}.log | cut -c1-200; done; done
echo END
