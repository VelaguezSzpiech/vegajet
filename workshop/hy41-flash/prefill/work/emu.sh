#!/bin/bash
# emu.sh: CPU proof (addresses + results) of all prefill kernels
cd /srv/dev/projects/hy41-flash/prefill/src; O=${O:-/srv/dev-bulk/builds/hy41/prefill}; H=../../heavy.sh
[ "$1" = nobuild ] && shift || $H /opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g1 -mf16c -mavx2 -fsanitize=address -w -Itests/hy41_emu -I. -Iops/kernels tests/test_hy41_prefill_emu.cpp -o $O/emu -fuse-ld=lld || exit 1; $H $O/emu $1
