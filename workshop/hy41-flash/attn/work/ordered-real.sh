#!/bin/bash
set -eu
cd ../src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
/opt/rocm-6.4.1/llvm/bin/clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -UNDEBUG -DHY41_EMU -DHY41_REAL_PROBE -Itests/hy41_hip_emu -I. -o $O/ordered_real tests/test_hy41_ordered_real.cpp tests/hy41_slice_control.cpp $O/obj/gguf_reader.o -pthread -Wno-everything
nice -n 19 ionice -c3 stdbuf -oL $O/ordered_real
