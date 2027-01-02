#!/bin/bash
# duo_sim.sh MODULE   Values against today's site, time, timelines of waves 0 and 1. Result: /srv/dev-bulk/builds/hy41/plain/MODULE.log
cd /srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain; export SIM_NOPAUSE=1; L=$O/$1.log; rm -f $L.part
./sim.sh bash -c "cd /srv/dev/projects/hy41-flash; for w in 0 1; do TL=1 SIM_TLW=\$w timeout 400 python3 -u plain/src/tools/hy41_site_sim.py $O/mod/$1.hsaco; echo wave \$w; python3 plain/src/tools/hy41_tl_long.py $O/tl.last\$w 0; cp $O/tl.last\$w $O/$1.w\$w; done" > $L.part 2>&1; mv $L.part $L
