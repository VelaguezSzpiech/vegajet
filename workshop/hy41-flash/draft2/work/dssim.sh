#!/bin/bash
# dssim.sh PROBE NAME BIN...   simulation of draft2/down/NAME on real layers, log work/down/NAME.log
B=/srv/dev-bulk/builds/hy41/draft2/down; R=/srv/dev-bulk/builds/hy41/ffn/rows; p=$1; n=$2; shift 2; mkdir -p /srv/dev/projects/hy41-flash/draft2/work/down; cd /srv/dev/projects/hy41-flash/draft2/work/down; export TMPDIR=$B
SIM_TRACES=$B/tr/$n ITERS=1 SIM_WORKERS=${SIM_WORKERS:-4} VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 /srv/dev/projects/irongate/sim/forecast $B/$p /srv/dev-bulk/builds/hy41/ffn/join/mod-next $B/$n $(for b in "$@"; do echo $R/$b.bin; done) > $n.log 2>&1; echo "$n done $?"; grep -E "routes 0|PASS|FAIL|WRONG|_down_rows_|rror" $n.log | cut -c1-190
