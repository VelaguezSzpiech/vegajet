#!/bin/bash
# all.sh   full comparison for 2, 3, 4 rows on three cards: real contents, also at 776 GB/s, normal numbers, lost lines; host-made launches in every case
cd /srv/dev/projects/hy41-flash/decode3/work/en3k; export HOST=/srv/dev-bulk/builds/hy41/decode3/en3k/new-c%d-k%d.txt
./pair.sh bits-real.log 1,11,21,31 2,3,4 0,1,2
PAR='{"dram":450.0}' ./pair.sh bits-dram450.log 11 2,3,4 0,1,2
NORMAL=1 ./pair.sh bits-normal.log 1,11,21,31 2,3,4 0,1,2
./pair.sh lost.log 1,31 2,3,4 0,1,2 lost
for f in bits-real bits-dram450 bits-normal lost; do echo "$f: $(tail -2 $f.log | paste -sd' ')"; done
