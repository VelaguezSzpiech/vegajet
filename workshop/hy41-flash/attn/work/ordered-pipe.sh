#!/bin/bash
set -eu
cd ../src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
for t in real edges; do
 clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -UNDEBUG -DHY41_TEST_PIPE -Dvj_hy41_ordered_values=vj_hy41_ordered_pipe -DHY41_EMU -DHY41_REAL_PROBE -Itests/hy41_hip_emu -I. -o $O/pipe_$t tests/test_hy41_ordered_$t.cpp tests/hy41_slice_control.cpp $O/obj/gguf_reader.o -pthread -Wno-everything
 nice -n 19 ionice -c3 stdbuf -oL $O/pipe_$t
done
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_ordered_pipe.hip $O/vj_hy41_ordered_pipe.hsaco
