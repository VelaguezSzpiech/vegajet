#!/bin/bash
# ffn_emu.sh [nobuild] LAYER TOKENS: CPU proof of the whole FFN list
cd /srv/dev/projects/hy41-flash/prefill/src; O=/srv/dev-bulk/builds/hy41/prefill/v4; b="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g1 -mf16c -mavx2 -fsanitize=address -w -Itests/hy41_emu -I. -Iops/kernels tests/test_hy41_prefill_ffn_emu.cpp -o $O/ffn_emu -fuse-ld=lld"
[ "$1" = nobuild ] && { shift; b=true; }; exec ../../heavy.sh bash -c "$b && ASAN_OPTIONS=detect_leaks=0 $O/ffn_emu $1 $2"
