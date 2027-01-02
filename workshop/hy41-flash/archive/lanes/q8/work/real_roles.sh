#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/q8/src
D=/srv/dev-bulk/builds/hy41/q8
F=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
test -f $F/VERIFIED-PART1
export TMPDIR=$D
g++ -std=c++20 -O1 -DHY41_EMU -w -I. tests/test_hy41_q8_roles_real.cpp core/gguf_reader.cpp -o $D/emu/real_roles
nice -n 19 ionice -c3 $D/emu/real_roles $F/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
