#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/flow/src
B=/srv/dev-bulk/builds/hy41/flow; export TMPDIR=$B OUT=$B/forward
mkdir -p $OUT
clang++ -std=c++20 -O2 -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -o $OUT/test tests/test_hy41_forward.cpp $B/obj/gguf_reader.o -pthread -Wno-everything
nice -n19 ionice -c3 stdbuf -oL $OUT/test /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of-00002.gguf
KERNELS=vj_hy41_out tools/hy41_build.sh kernels
