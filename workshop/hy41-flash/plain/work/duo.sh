#!/bin/bash
# duo.sh [MODULE]   Seconds only: values against today's site, time, long steps of waves 0, 1 and 2 (group 3).
cd /srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain; m=${1:-site_duo}; export SIM_NOPAUSE=1
timeout 110 ./light.sh timeout 58 bash -c "for w in 0 1 2; do TL=1 SIM_TLW=\$w python3 plain/src/tools/hy41_site_sim.py $O/mod/$m.hsaco | grep simul; done" | cut -c1-230
for w in 0 1 2; do echo "wave $w"; python3 plain/src/tools/hy41_tl_long.py $O/tl.last$w 3; done
python3 plain/src/tools/hy41_duo_chain.py $O/tl.last0 $O/tl.last1 $O/tl.last2
