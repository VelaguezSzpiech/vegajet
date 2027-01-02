#!/bin/bash
# test_one.sh   bit test of the one launch on real weights of all 41 layers, address sanitizer, CPU only
S=/srv/dev-bulk/builds/hy41/decode3/w-one; O=/srv/dev-bulk/builds/hy41/decode3/once; R=/srv/dev/projects/hy41-flash; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; cd $S
timeout 580 $R/heavy.sh /opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g0 -mf16c -mavx2 -ffp-contract=off -fsanitize=address -w -Itests/hy41_emu -I. -Iinclude -Iops/kernels -fuse-ld=lld tests/test_hy41_prefill_one.cpp core/gguf_reader.cpp -o $O/test_one || exit 1
ASAN_OPTIONS=detect_leaks=0 $R/heavy.sh timeout 590 $O/test_one $M-0000{1,2}-of-00002.gguf 3
