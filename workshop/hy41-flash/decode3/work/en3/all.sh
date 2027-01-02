#!/bin/bash
# all.sh   the full comparison: today's list (parallel_g), real contents, product cells from vj_hy41_site_en_kv; the same at 776 GB/s; normal numbers; lost cells on every card
B=/srv/dev-bulk/builds/hy41/decode3/en3; export TMPDIR=$B DUMP=$B/dump-base MOD=${1:-$B/mod/vj_hy41_engram3.hsaco}
./pair.sh bits-real.log 1,11,21,31 0,1,16 0,1,2 kv
PAR='{"dram":450.0}' ./pair.sh bits-real-dram450.log 1,11,21,31 16 0,1,2 kv
NORMAL=1 ./pair.sh bits-random.log 1,11,21,31 1,16 0,1,2 kv
./pair.sh lost.log 1,31 16 0,1,2 lost
for f in bits-real bits-real-dram450 bits-random lost; do echo "$f: $(tail -2 $f.log | head -1)"; done
