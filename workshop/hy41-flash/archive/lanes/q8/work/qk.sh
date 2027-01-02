#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
F=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
test -f $F/VERIFIED-PART1
export TMPDIR=$D ROCM_PATH=/opt/rocm-6.4.1
./hs.sh qk qk vj_hy41_q8_qk.hip -ffp-contract=off
python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_qk.hiph $D/hs/qk/qk.hsaco
cd ../src
g++ -std=c++20 -O1 -DHY41_EMU -w -ffp-contract=off -I. tests/test_hy41_q8_qk.cpp core/gguf_reader.cpp -o $D/emu/qk
nice -n 19 ionice -c3 $D/emu/qk $F/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
