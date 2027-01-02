#!/bin/bash
# dxsim.sh NAME BIN...   simulation of split9/NAME on ffn's real layers; log NAME.log, traces tr/NAME
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; R=/srv/dev-bulk/builds/hy41/ffn/rows; n=$1; shift; export TMPDIR=$O
SIM_TRACES=$O/tr/$n-b ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 /srv/dev/projects/irongate/sim/forecast $O/dxprobe /srv/dev-bulk/builds/hy41/ffn/join/mod-next $O/$n $(for b in "$@"; do echo $R/$b.bin; done) > $n-b.log 2>&1; echo "$n done $?"; grep -E "routes 0|PASS|FAIL|WRONG|_x64_rows_[0-9]+  " $n-b.log | cut -c1-200
