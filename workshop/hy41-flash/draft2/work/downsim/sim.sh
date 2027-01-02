#!/bin/bash
# sim.sh   k-row expert down with the modules of the drafted engine (eng7), three formats, newest simulator; compares every bit with the one-row kernel
cd /srv/dev/projects/hy41-flash/draft2/work/downsim; B=/srv/dev-bulk/builds/hy41/ffn/rows; M=/srv/dev-bulk/builds/hy41/draft2/eng7/mod
ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 ../../../sim.sh nice -n 15 python3 -B /srv/dev/projects/irongate/sim/record.py --summary $PWD/down.json --out $PWD/down.jsonl -- $B/down_probe $M $M $B/down24.bin $B/down12.bin $B/down5.bin > down.log 2>&1; echo "rc $?" >> down.log
