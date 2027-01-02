#!/bin/bash
# jtrace.sh FMT   traces of today's one-row down and of down_x64 (split8/x64-w4) in tr/jFMT
W=/srv/dev-bulk/builds/hy41/split8/x64-w4; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
SIM_TRACES=$O/tr/j$1 REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 600 /srv/dev/projects/irongate/sim/forecast $W/probe $W/mod --only $1 > j$1.log 2>&1; echo "rc $?"; grep -hE "^BITS|FAIL|vj_hy41" j$1.log | grep -v manifest | cut -c1-150; ls -la $O/tr/j$1
