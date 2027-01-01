#!/bin/bash
# emu.sh  every form of the q8s kernel on the CPU emulator (through ../../light.sh)
cd /srv/dev/projects/hy41-flash/q8/src; O=/srv/dev-bulk/builds/hy41/q8/emu; mkdir -p $O; rc=0
t() { n=$1; shift; g++ -std=c++20 -O1 -w -DHY41_EMU -I. "$@" tests/test_hy41_q8s_emu.cpp -o $O/$n 2> $O/$n.err || { head -20 $O/$n.err; rc=1; return; }; echo "== $n"; $O/$n || { echo "exit $?"; rc=1; }; }
t l8 -DVJ_Q8S_ONE=1; t m8; t m16 -DVJ_Q8S_WAVES=16; t l4 -DVJ_Q8S_WAVES=4; t m1 -DVJ_Q8S_WAVES=1
t f1x3 -DVJ_Q8S_WAVES=1 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1; t f4x2 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=2; t f8x2 -DVJ_Q8S_FLAT=2; t f16x3 -DVJ_Q8S_WAVES=16 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1
t x2 -DVJ_Q8S_SPLIT=2 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1; t x3 -DVJ_Q8S_SPLIT=3 -DVJ_Q8S_FLAT=2 -DVJ_Q8S_ONE=1; t x4 -DVJ_Q8S_SPLIT=4 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=3 -DVJ_Q8S_ONE=1; t x6 -DVJ_Q8S_SPLIT=6 -DVJ_Q8S_WAVES=4 -DVJ_Q8S_FLAT=2 -DVJ_Q8S_ONE=1
exit $rc
