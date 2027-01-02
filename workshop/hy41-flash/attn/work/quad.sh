#!/bin/bash
set -eu
cd ../src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
D=$O/mod/quad_cpu; mkdir -p $D
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_ORDERED_SPLIT -DHY41_ORDERED -DHY41_TEST_QUAD -DHY41_EMU -DHY41_REAL_PROBE -Itests/hy41_hip_emu -I. -o $O/quad_cpu tools/hy41_slice_probe.cpp tests/hy41_slice_control.cpp tests/hy41_pipe_control.cpp $O/obj/gguf_reader.o -pthread -Wno-everything
nice -n 19 ionice -c3 stdbuf -oL $O/quad_cpu $D
