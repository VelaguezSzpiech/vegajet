#!/bin/bash
# CPU only. Overlay the minimal merged headers on this worktree and link the existing stand-in.
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spb/src
B=$DEV_BULK/builds/hy41; O=$B/s1227b/spb; I=$O/int; D=$B/s1227b/spd/merge2; P=$B/prod
export TMPDIR=$I/tmp
mkdir -p $I/{mod,tmp}
tree=$(git merge-tree --write-tree e45ed2e9 ae8843a5)
echo "$tree"
git archive $tree $(git diff --name-only e45ed2e9 $tree -- core/ tools/ |grep -E '(hpp|inc|cpp)$') |tar xf - -C $I
for p in $D/mod/*.hsaco $O/k/vj_hy41_rmp.hsaco;do ln -s $p $I/mod/; done
for p in $D/{k-*,one-base}.txt $D/pmod; do ln -s $p $I/; done
bash ../../prod/study/sums.sh $I/mod
cp $D/index_all.txt $I/index_all.txt; grep '^vj_hy41_rmp.hsaco ' $O/index_all.txt >>$I/index_all.txt
MEM=2500M ../../heavy.sh g++ -std=c++20 -w -O1 -I$I -I$I/tools -I. -Itools -I$D/cmake/generated -Iinclude -I/usr/include/libdrm --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT $I/tools/hy41_engine.cpp -c -o $I/engine.o
../../heavy.sh g++ -o $I/replay_all $I/engine.o $D/obj/{prompt,hsaco_gate}.o $P/obj/grid_planner.o $B/prefill/lists/after/gguf.o $B/prefill/order/kfd.o -lpthread -ldl
export VJ_HY41_FAR_ONE=1 VJ_HY41_RMP=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_DIRECT=4 VJ_HY41_PATCH_CHECK=1 LIMIT=260 WAY=31
EXTRA='--cache q5 --prompt-rows 128' bash ../work/replay-int.sh $I/deep.log 1048576 sw-bnd:zeros=2047:32: sw-at-7936:zeros=8000:48: sw-at-36736:zeros=36865:32: sw-at-199936:zeros=200000:16: sw-at-980032:zeros=980096:16:
tail -5 $I/deep.log
