#!/bin/bash
# addr_all.sh   everything, then each buffer in turn 64 bytes short (kernel must run out of it: rc 70)
cd /srv/dev/projects/hy41-flash/split/work; O=/srv/dev-bulk/builds/hy41/split7
bash addr.sh split 1,2; bash addr.sh site
export EDGES=end LOGS=0
grep -a "^BUFFER" $O/addr.out | tail -1
for n in ${CUT:-$(seq 0 45)}; do HY41_SHORT=$n bash addr.sh site; grep -a "(cut)" $O/addr.out; done
