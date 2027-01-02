#!/bin/bash
# raw-bits.sh BASE NEW LOG   today's site against the new one, 66 sites with real weights
cd /srv/dev/projects/hy41-flash; ./sim.sh timeout 900 python3 -u ffn/raw/tools/hy41_site_duo_proof.py $1 $2 > $3 2>&1; echo "rc=$?" >> $3
