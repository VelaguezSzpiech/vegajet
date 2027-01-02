#!/bin/bash
# rowsread.sh : builds and runs rowsread.cpp (disk and processor only, no cards)
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; export TMPDIR=$T/tmp; P=/srv/dev/projects/ds41-iq1m; cd $T/ship; O=$(ls $T/ship1/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill')
g++ -std=c++17 -O3 -DNDEBUG -fopenmp -DVEGAJET_CPU_ONLY -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm $P/clctx/work/chat/rowsread.cpp $O -o $T/tmp/rowsread -lpthread -ldl 2>&1 | grep -E "error|undefined" -A2 | head
for n in "0 1200" "2000 1200" "6000 60" "7000 3000"; do env VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/cldraft/src/tests/data/engram_hash_tables.bin $T/tmp/rowsread $P/clrace3/work/long/p12k_on.ids $n 2>&1 | grep -v "^$" | tail -2; done
