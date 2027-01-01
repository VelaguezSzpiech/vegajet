#!/bin/bash
set -eu
P=/srv/dev-bulk/builds/hy41; O=$P/prod; B=$P/s1227b/spc; export TMPDIR=$B/tmp
../../heavy.sh g++ -o $B/pair/replay $B/obj/{engine,prompt}.o $O/obj/{hsaco_gate,grid_planner}.o $P/prefill/lists/after/gguf.o $P/prefill/order/kfd.o -lpthread -ldl
! strings $B/pair/replay | grep -q /dev/kfd
EXTRA='--cache q5' bash ../work/replay_pair.sh $B/pair/$1.log 1048576 sw-at-1920:zeros=2177:1: sw-at-1984:zeros=2113:1: sw-at-960000:zeros=960193:1:
