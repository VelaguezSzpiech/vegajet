#!/bin/bash
cd /srv/dev/projects/hy41-flash/split/work/latents; echo "$1 $(sha256sum < /srv/dev-bulk/builds/hy41/split9/at/$1.hsaco | cut -c1-16)"; for a in "w 0" "w 128" "w 320" "w 1536" "w 1856" "s 0" "s 128" "s 320" "s 1536" "s 1856"; do ../../../sim.sh timeout 500 python3 sim.py $1 $a 2>&1 | tail -1 | cut -c1-300; done; echo DONE
