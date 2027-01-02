#!/bin/bash
set -eu
cd ../src
B=/srv/dev-bulk/builds/hy41/math
export TMPDIR=$B
g++ -std=c++20 -O2 -Wno-attributes -Wno-unknown-pragmas -DHY41_EMU -ffp-contract=off -march=native -I. -Iinclude tests/test_hy41_head_step.cpp -o $B/stepcheck
nice -n19 ionice -c3 $B/stepcheck /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001* 5515968 $B/x.bin
