#!/bin/bash
cd /srv/dev/projects/hy41-flash/prefill/src; exec ../../heavy.sh bash -c "/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g1 -mf16c -mavx2 -ffp-contract=off -fsanitize=address -w -Itests/hy41_emu -I. tests/test_hy41_prefill_moe_emu.cpp -o /srv/dev-bulk/builds/hy41/prefill/v3/moe_emu -fuse-ld=lld && /srv/dev-bulk/builds/hy41/prefill/v3/moe_emu $*"
