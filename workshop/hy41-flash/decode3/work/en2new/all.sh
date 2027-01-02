#!/bin/bash
# sim.sh all.sh   bits (4 contents, 3 cards, layers 1 and 11), lost cells and lines, whole block old and new with the product, real list addresses
cd /srv/dev/projects/hy41-flash/decode3/work/en2new; B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en2; M=$B/decode3/hand-en2/mod/vj_hy41_engram2.hsaco,$B/decode3/hand-en2/mod/vj_hy41_engram2_trips.hsaco
./go.sh pair4.log python3 -B pair.py $E/dump-en2l $M 1,11 4
LOST=$E/lost ./go.sh lost.log python3 -B pair.py $E/dump-en2 $M 11 6 1
ALL=1 LOST=$E/lost ./go.sh lost-sync.log python3 -B pair.py $E/dump-en2 $M 11 1 2
./go.sh block-en2.log python3 -B real.py $E/dump-en2 $B/draft2/eng14/mod,$B/decode3/hand-en2/mod 1,11 0
./go.sh block-gate1.log python3 -B real.py $E/dump-base $B/draft2/eng14/mod 11 0
echo finished
