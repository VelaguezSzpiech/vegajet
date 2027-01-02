#!/bin/bash
# joinsim.sh NAME G_D...   split9/NAME in the simulator against today's two launches; log join-NAME-G_D.log, traces tr/NAME-G_D
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O; n=$1; shift
for f in "$@"; do SIM_TRACES=$O/tr/$n-$f SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 850 /srv/dev/projects/irongate/sim/forecast $O/joinprobe $O/$n --only $f > join-$n-$f.log 2>&1; echo "rc $? $f"; grep -E "BITS|FAIL|ALL PASS|rror|dead|^vj_hy41" join-$n-$f.log | cut -c1-170; done
