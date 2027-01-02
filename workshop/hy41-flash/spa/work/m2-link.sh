#!/bin/bash
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spa/src
B=/srv/dev-bulk/builds/hy41; O=$B/s1227b/spa/m2; A=$B/s1227b/spa/ab; D=$B/s1227b/spd/merge2; P=$B/prod; export TMPDIR=$O/tmp
grep -qx 'ae8843a550cf4d548db53095503e0763e75f2fa0' $D/COMMIT
mkdir -p $O/{inc/core,tmp,obj}
for p in $(git diff --name-only 05b23d05 ae8843a5 -- core); do git show ae8843a5:$p > $O/inc/$p; done
ln -s $D/{mod,pmod,index_all.txt,one-base.txt,k-attn.txt,k-en3.txt,k-walk.txt,k-en3-rt.txt,k-exp.txt,k-one.txt} $O/
f=(-std=c++20 -w -O1 -DTEST_M2 -I$O/inc -I$A/inc -I../work -I. -I$D/cmake/generated -Iinclude -I/usr/include/libdrm)
../../heavy.sh g++ "${f[@]}" -c $A/abaudit.cpp -o $O/obj/abkfd.o
../../heavy.sh g++ -o $O/replay $D/obj/{engine,prompt,hsaco_gate}.o $O/obj/abkfd.o $P/obj/grid_planner.o $B/prefill/lists/after/gguf.o -lpthread -ldl
echo 'PASS M2 engine, instrumented stand-in link'
