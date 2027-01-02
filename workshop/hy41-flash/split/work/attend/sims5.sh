#!/bin/bash
cd /srv/dev/projects/hy41-flash/split/work/attend; for a in "w32 0 1536 22" "s32 1 1536 11" "s32 1 1856 11" "w32 0 320 22" "w32 0 0 22" "s32 1 320 11" "s32 1 0 11"; do ../../../sim.sh timeout 300 python3 sim5.py ${M:-score5} $a 2>&1 | tail -1 | cut -c1-230; done; echo DONE
