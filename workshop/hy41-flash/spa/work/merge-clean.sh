#!/bin/bash
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spa/src
B=/srv/dev-bulk/builds/hy41; O=$B/s1227b/spa/merge-only; P=$B/prod; export TMPDIR=$O/tmp
mkdir -p $O/{tmp,obj,mod}
python3 -B - "$O" <<'PY'
import sys,pathlib
s=pathlib.Path('CMakeLists.txt').read_text(); p=s.index('set(VJ_GATE_MANIFEST');q=s.index('file(CONFIGURE OUTPUT',p); q=s.index('\n',q)
pathlib.Path(sys.argv[1],'inc','CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.21)\nproject(isolated_gate NONE)\n'+s[p:q]+'\n')
PY
../../heavy.sh cmake -S $O/inc -B $O/cmake
f=(-std=c++20 -w -I$O/inc -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm)
../../heavy.sh g++ "${f[@]}" -O2 -c core/hsaco_gate.cpp -o $O/obj/hsaco_gate.o
../../heavy.sh g++ "${f[@]}" -O2 tests/test_hy41_module_gate.cpp $O/obj/hsaco_gate.o $P/obj/grid_planner.o -o $O/t_gate
for p in $P/mod/*.hsaco; do [[ $p == *stripe_index* ]] || ln -s "$p" $O/mod/; done
ln -s $O/vj_hy41_stripe_index.hsaco $O/mod/
ln -s $P/pmod $P/{one-base,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one}.txt $O/
bash ../../prod/study/sums.sh $O/mod
cp $B/s1227b/spa/index_all.txt $O/index_all.txt
echo 'vj_hy41_stripe_index.hsaco vj_hy41_far_merges 256 256' >>$O/index_all.txt
$O/t_gate $O/mod/*.hsaco $O/pmod/*.hsaco
MEM=2500M ../../heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 "${f[@]}" -O1 -DHY41_WITH_PROMPT -MD -MF $O/obj/engine.d -c tools/hy41_engine.cpp -o $O/obj/engine.o
base=($O/obj/engine.o $P/obj/prompt.o $O/obj/hsaco_gate.o $P/obj/grid_planner.o)
g++ -o $O/replay_all "${base[@]}" $B/prefill/lists/after/gguf.o $B/prefill/order/kfd.o -lpthread -ldl
g++ -o $O/hy41_all "${base[@]}" $P/obj/{gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
VJ_HY41_MERGE_ROWS=1 VJ_HY41_PATCH_CHECK=1 JUNK=1 ARG_CHECK=1 EXTRA='--cache q5' LIMIT=180 bash ../work/clean-replay_all.sh $O/replay.log 1048576 sw-bnd:zeros=2047:12: sw-at-7936:zeros=8000:16: sw-at-199936:zeros=200000:8: sw-at-980096:zeros=980144:8:
grep -E 'JUNK CHECK|outside every buffer|^rc=|^CHECK card ' $O/replay.log
grep -qx 'rc=0' $O/replay.log && grep -qx 'JUNK CHECK PASS' $O/replay.log
