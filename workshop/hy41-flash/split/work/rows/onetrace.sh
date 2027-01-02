#!/bin/bash
# onetrace.sh FMT REALBIN   today's one-row module with stored traces in tr/oneFMT, then the limits one at a time
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O REAL=/srv/dev-bulk/builds/hy41/ffn/rows/$2.bin
SIM_TRACES=$O/tr/one$1 ROWS_SFX=_o REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 600 /srv/dev/projects/irongate/sim/forecast $O/onceprobe $O/final --only $1 --batch 1 --kmin 1 --kmax 1 > one$1.log 2>&1; echo "rc $?"
t=$(ls $O/tr/one$1/* | grep -v rows | grep "gu_s64_$1" | head -1); echo "$t"; timeout 250 python3 -B why.py "$t"
