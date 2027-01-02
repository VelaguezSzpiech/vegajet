#!/bin/bash
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spa/src
B=/srv/dev-bulk/builds/hy41; O=$B/s1227b/spa/ab; P=$B/prod
mkdir -p $O/{inc,tmp,obj,mod}; export TMPDIR=$O/tmp
tree=$(git merge-tree --write-tree c4e4bdb3 e82c1e99); echo "$tree" >$O/TREE
# Overlay only the changed sources, never clone a build or change prod.
for p in $(git diff --name-only HEAD "$tree" -- core tools/hy41_engine.cpp ops/kernels/hsaco_gates.txt); do mkdir -p "$O/inc/$(dirname "$p")"; git show "$tree:$p" > "$O/inc/$p"; done
for p in $P/mod/*.hsaco; do [[ $p == *stripe_index* ]] || ln -s "$p" $O/mod/; done
ln -s $B/s1227b/spa/A-direct-01/mod/vj_hy41_stripe_index.hsaco $B/s1227b/spb/B-query-01/mod/vj_hy41_far_query.hsaco $O/mod/
ln -s $P/pmod $P/{one-base,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one}.txt $O/
bash ../../prod/study/sums.sh $O/mod
cp $P/index_all.txt $O/index_all.txt
for s in spa spb; do grep -E ' vj_hy41_far_(query|direct) ' $B/s1227b/$s/index_all.txt >>$O/index_all.txt; done
cmp $O/mod/SHA256SUMS $B/s1227b/spd/merge1/mod/SHA256SUMS
cmp $O/inc/ops/kernels/hsaco_gates.txt <(git show 42cdac42:ops/kernels/hsaco_gates.txt)
# D's read-only generated gate matches this same manifest. Reuse its gate object.
MEM=2500M ../../heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I$O/inc -I. -I$B/s1227b/spd/merge1/cmake/generated -Iinclude -I/usr/include/libdrm -DHY41_WITH_PROMPT -MD -MF $O/obj/engine.d -c $O/inc/tools/hy41_engine.cpp -o $O/obj/engine.o
echo 'PASS isolated engine build'
