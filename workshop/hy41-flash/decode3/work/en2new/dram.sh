#!/bin/bash
# sim.sh dram.sh   the whole block with card memory at 776 instead of 966 GB/s (order of the coordinator, 23:2x)
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en2; export PAR='{"dram":450.0}'
./go.sh block-en2-dram450.log python3 -B real.py $E/dump-en2 $B/draft2/eng14/mod,$B/decode3/hand-en2/mod 11 0
./go.sh block-base-dram450.log python3 -B real.py $E/dump-base $B/draft2/eng14/mod 11 0
