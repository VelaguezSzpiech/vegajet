#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
R=/opt/rocm-6.4.1; export PATH=$R/llvm/bin:$PATH
F=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
test -f $F/VERIFIED-PART1
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_q8_heads.hip $O/vj_hy41_q8_heads.hsaco
g++ -std=c++20 -O1 -w -ffp-contract=off -DHY41_EMU -I. tests/test_hy41_slice_heads.cpp $O/obj/gguf_reader.o -o $O/slice_heads
nice -n 19 ionice -c3 $O/slice_heads $F/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
