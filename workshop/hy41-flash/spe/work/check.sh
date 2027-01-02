#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spe/src
export B=/srv/dev-bulk/builds/hy41/s1227b/spe/v2
export TMPDIR=$B/tmp
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
clang++ -O1 -g0 -std=c++20 -ffp-contract=off -march=native -fsanitize=address,undefined -fno-sanitize-recover=all -Itests/hy41_emu -I. tests/test_hy41_split16.cpp core/gguf_reader.cpp -Wno-everything -o $B/check
$B/check $W $B > $B/offsets
$B/check $W
