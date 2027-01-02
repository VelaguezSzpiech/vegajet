#!/bin/bash
# bash merge.sh directory; runtime is built later, only if gate and stand-in pass
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spd/src
b=$DEV_BULK/builds/hy41; o=$b/s1227b/spd/$1; mkdir "$o"; mkdir "$o"/{obj,tmp}; export TMPDIR=$o/tmp
p=$b/prod; h=../../heavy.sh
$h cmake -S . -B "$o/cmake" -DVEGAJET_CPU_ONLY=ON >"$o/tmp/cmake.log" 2>&1
f=(-std=c++20 -w -I. -I"$o/cmake/generated" -Iinclude -I/usr/include/libdrm)
$h g++ "${f[@]}" -O2 -c core/hsaco_gate.cpp -o "$o/obj/hsaco_gate.o"
$h g++ "${f[@]}" -O2 tests/test_hy41_module_gate.cpp "$o/obj/hsaco_gate.o" "$p/obj/grid_planner.o" -o "$o/t_gate"
MEM=2500M $h g++ "${f[@]}" -O1 --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT tools/hy41_engine.cpp -c -o "$o/obj/engine.o"
MEM=2500M $h g++ "${f[@]}" -O1 --param ggc-min-expand=5 --param ggc-min-heapsize=16384 tools/hy41_prompt.cpp -c -o "$o/obj/prompt.o"
base=("$o/obj/engine.o" "$o/obj/prompt.o" "$o/obj/hsaco_gate.o" "$p/obj/grid_planner.o")
$h g++ -o "$o/replay_all" "${base[@]}" "$b/prefill/lists/after/gguf.o" "$b/prefill/order/kfd.o" -lpthread -ldl
$h g++ -o "$o/hy41_all" "${base[@]}" "$p"/obj/{gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
for t in serve prefix; do $h g++ "${f[@]}" -O1 tests/test_hy41_$t.cpp -o "$o/test_$t"; "$o/test_$t"; done
for n in one-base k-attn k-en3 k-walk k-en3-rt k-exp k-one; do cp -L "$p/$n.txt" "$o/"; done
cp -L "$p/index_all.txt" "$o/"
cp -rL "$p/live"/{mod,pmod} "$o/"
cp -L "$b/s1227b/spb/B-query-01/mod/vj_hy41_far_query.hsaco" "$o/mod/"
grep '^vj_hy41_far_query.hsaco ' "$b/s1227b/spb/index_all.txt" >> "$o/index_all.txt"
if grep -q '^vj_hy41_far_direct ' ops/kernels/hsaco_gates.txt; then
 cp -L "$b/s1227b/spa/A-direct-01/mod/vj_hy41_stripe_index.hsaco" "$o/mod/"
 grep 'vj_hy41_far_direct' "$b/s1227b/spa/index_all.txt" >> "$o/index_all.txt"
fi
cp -L "$b/s1227b/spc/planmod/vj_hy41_prefill_rows128.hsaco" "$o/pmod/"
grep '^vj_hy41_prefill_rows128.hsaco ' "$b/s1227b/spc/pair/index.txt" >> "$o/index_all.txt"
if grep -q '^vj_hy41_rmp_k2 ' ops/kernels/hsaco_gates.txt; then
 cp -L "$b/s1227b/spb/B-rmp-01/mod/vj_hy41_rmp.hsaco" "$o/mod/"
 grep '^vj_hy41_rmp.hsaco ' "$b/s1227b/spb/index_all.txt" >> "$o/index_all.txt"
fi
for d in mod pmod; do (cd "$o/$d"; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f"|cut -d' ' -f1)" "$(stat -c%s "$f")" "$f"; done > SHA256SUMS); done
$h "$o/t_gate" "$o"/{mod,pmod}/*.hsaco | tail -3
git rev-parse HEAD > "$o/COMMIT"
