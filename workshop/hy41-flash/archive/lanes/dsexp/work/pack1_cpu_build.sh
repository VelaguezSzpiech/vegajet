#!/bin/bash
# pack1_cpu_build.sh: build the CPU emulator tests and layout check through one heavy lock.
set -eu
R=/srv/dev/projects/hy41-flash/dsexp
B=/srv/dev-bulk/builds/hy41/dsexp/pack1
E=$B/emu; mkdir -p "$E" "$B/layout"
cd "$R/src"
common="-std=c++20 -O1 -w -DHY41_EMU -I. -DTEST_EXP -DVJ_HY_AHEAD=1"
g++ $common -DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 tests/test_hy41_row1_emu.cpp -o "$E/r181"
g++ $common -DVJ_HY_FMT=18 -DVJ_HY_DOWN=0 tests/test_hy41_row1_emu.cpp -o "$E/r180"
g++ $common -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 tests/test_hy41_row1_emu.cpp -o "$E/r220"
g++ $common -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_IQ2_DICT tests/test_hy41_row1_emu.cpp -o "$E/r220d"
g++ $common -DVJ_HY_FMT=16 -DVJ_HY_DOWN=0 tests/test_hy41_row1_emu.cpp -o "$E/r160"
OUT="$B/layout" bash tools/hy41_exp_layout_check.sh
ls -l "$E" "$B/layout"
