#!/bin/bash
# CPU proof of the split kernels
S=$(cd "$(dirname "$0")/../src" && pwd); T=/srv/dev-bulk/builds/hy41/pq2/test_split
timeout 1500 $S/../../light.sh bash -c "cd $S && /opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O1 -g0 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels tests/test_hy41_prefill_split.cpp -o $T -fuse-ld=lld && timeout 55 $T"
