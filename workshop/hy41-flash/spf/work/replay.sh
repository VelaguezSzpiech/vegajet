#!/bin/bash
# M3 host delta + CPU stand-in only. Does not link the device runtime.
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spf/src
b=$DEV_BULK/builds/hy41; o=$b/s1227b/spf; d=$b/s1227b/spd; z=$o/${1:-split2}; export TMPDIR=$o/tmp
f=(-std=c++20 -w -I. -I"$o/cmake/generated" -Iinclude -I/usr/include/libdrm)
MEM=2500M ../../heavy.sh g++ "${f[@]}" -O1 --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT tools/hy41_engine.cpp -c -o "$z/engine.o"
../../heavy.sh g++ -o "$z/replay_all" "$z/engine.o" "$d/merge3/obj/prompt.o" "$o/obj/hsaco_gate.o" "$b/prod/obj/grid_planner.o" "$b/prefill/lists/after/gguf.o" "$b/prefill/order/kfd.o" -lpthread -ldl
mkdir -p "$z/mod"
for m in "$d/live-candidate/mod/"*.hsaco; do n=${m##*/}; if [[ $n == vj_hy41_stripe_index.hsaco ]]; then m=$z/$n; fi; ln -sfn "$m" "$z/mod/$n"; done
(cd "$z/mod"; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum "$f"|cut -d' ' -f1)" "$(stat -Lc%s "$f")" "$f"; done > SHA256SUMS)
cp "$d/merge3/index_all.txt" "$z/index_all.txt"
printf 'vj_hy41_stripe_index.hsaco vj_hy41_far_screen_rows 112 112\nvj_hy41_stripe_index.hsaco vj_hy41_far_refine 152 152\n' >> "$z/index_all.txt"
"$o/t_gate" "$z/mod/"*.hsaco "$d/live-candidate/pmod/"*.hsaco
MEM=5G ../../heavy.sh python3 -B ../work/replay.py "$z"
