#!/bin/bash
# attn_emu.sh: CPU proof of the batched attention half: window and sparse, at the start, across the window's edge, around the ring
cd ${S:-/srv/dev/projects/hy41-flash/prefill/work/next}; O=${O:-/srv/dev-bulk/builds/hy41/prefill/v5}; H=/srv/dev/projects/hy41-flash/light.sh
exec $H bash -c "/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g1 -mf16c -mavx2 -fsanitize=address -w -Itests/hy41_emu -I. -Iops/kernels tests/test_hy41_prefill_attn_emu.cpp -o $O/attn_emu -fuse-ld=lld || exit 1; export ASAN_OPTIONS=detect_leaks=0:quarantine_size_mb=16; for a in '2 0 32 3' '2 480 64 2' '2 992 64 3' '1 0 64 3' '1 1984 64 2' '3 5120 32'; do $O/attn_emu \$a; done"
