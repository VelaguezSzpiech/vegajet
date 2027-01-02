#!/bin/bash
# duo_build.sh   Compile vj_hy41_site_duo.hip, then duo.sh (short form)
cd /srv/dev/projects/hy41-flash; FP= ONLY="site_duo vj_hy41_site_duo.hip" timeout 100 ./light.sh plain/src/tools/hy41_plain_build.sh 2>&1 | grep -E "error|name" | grep -oE "error.*|private\S+ [0-9]+|group_seg\S+ [0-9]+|vgpr_\S+ [0-9]+" | paste -s
plain/work/duo.sh | grep -E "simul|own part" | cut -c1-215
