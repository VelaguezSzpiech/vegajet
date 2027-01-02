#!/bin/bash
set -eu
R=/srv/dev/projects/hy41-flash/dsexp
B=/srv/dev-bulk/builds/hy41/dsexp/pack7
E=$B/emu; mkdir -p "$E"
cd "$R/src"
common="-std=c++20 -O1 -w -DHY41_EMU -I. -DTEST_EXP -DVJ_HY_AHEAD=1 -DVJ_HY_LOWREG=1 -DVJ_HY_VGPR=40"
one() { name=$1; fmt=$2; down=$3; extra=$4; f=$E/$name; [ -x "$f" ] && return 0; ../../light.sh g++ $common -DVJ_HY_FMT=$fmt -DVJ_HY_DOWN=$down $extra tests/test_hy41_row1_emu.cpp -o "$f"; }
one r230 23 0 ""
one r231 23 1 ""
one r210 21 0 ""
one r211 21 1 ""
one r180 18 0 ""
one r181 18 1 ""
one r160 16 0 ""
one r220 22 0 "-DVJ_HY_IQ2_DICT"
ls -l "$E"
