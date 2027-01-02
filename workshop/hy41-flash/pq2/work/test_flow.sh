#!/bin/bash
# test_flow.sh build | LAYERS N CHUNKS HALVES [DENSE_LAYERS] [ALL_LOGITS] [TWO_ROWS]   split launch list against the whole-matrix list on the CPU
S=$(cd "$(dirname "$0")/../src" && pwd); O=/srv/dev-bulk/builds/hy41/pq2; cd $S; CC="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O1 -g0 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels"; set -e
if [ "$1" = build ]; then mkdir -p $O/flow; ../../heavy.sh timeout 900 $CC -c tests/test_hy41_prefill_flow.cpp -o $O/obj_flow.o; [ $O/obj_step.o -nt tests/hy41_step_emu_tu.cpp ] || ../../heavy.sh timeout 900 $CC -c tests/hy41_step_emu_tu.cpp -o $O/obj_step.o; $CC $O/obj_flow.o $O/obj_step.o -o $O/test_flow -fuse-ld=lld; echo built; exit; fi
exec ../../heavy.sh timeout ${T:-570} $O/test_flow $1 $2 $3 0 ${5:-3} $O/flow ${6:-0} 0 0 $4 ${7:-0}
