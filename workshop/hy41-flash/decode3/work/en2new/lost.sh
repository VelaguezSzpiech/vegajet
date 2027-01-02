#!/bin/bash
# sim.sh lost.sh   lost product cells, lost lines, lost sums between the groups: old and new kernels; limits cut to a few looks (cells, lines), 40 us or 0 (sums of the groups). nan = the simulator stopped in the wait for sums, status read there
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en2; M=$B/decode3/hand-en2/mod/vj_hy41_engram2.hsaco,$B/decode3/hand-en2/mod/vj_hy41_engram2_trips.hsaco
LOST=$E/lost ./go.sh lost.log python3 -B pair.py $E/dump-en2l $M 11 6 1
ALL=1 LOST=$E/lost ./go.sh lost-sync.log python3 -B pair.py $E/dump-en2l $M 11 1 2
