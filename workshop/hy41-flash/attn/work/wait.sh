#!/bin/bash
set -euo pipefail
cd ../src
ulimit -c 0
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
for d in ordered_bundle slice ${QUAD_MODULE:-}; do
 python3 -B ../../synth/src/tools/hy41_wait_resources.py $O/mod/$d | grep -E '^vj_hy41_(ordered[^ ]*|slice[^ ]*|quad_[^ ]*|attend) '
done | sort -u > $O/attn-resources
g++ -std=c++20 -O1 -UNDEBUG -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm tests/test_hy41_attn_wait.cpp $O/obj/{kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/attn_wait
$O/attn_wait < $O/attn-resources
