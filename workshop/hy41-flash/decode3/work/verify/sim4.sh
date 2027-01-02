#!/bin/bash
# the k = 4 lists again, without the screen (its first attempt ran out of the 700 MiB)
cd /srv/dev/projects/hy41-flash/decode3/work/verify; E=/srv/dev-bulk/builds/hy41/decode3/en3k
for f in "1 4" "0 4" "2 4" "1 2" ; do set -- $f; [ $2 = 4 ] || continue; ../../../sim.sh timeout 1500 python3 -B simall.py $E/new-c$1-k$2.txt /srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod $1 sim-c$1-k$2.json; done
