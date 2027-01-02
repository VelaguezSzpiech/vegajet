#!/bin/bash
# oncesim.sh FMT KMIN KMAX [REALBIN]   new form in the simulator; bits against the one-row kernel; log once-FMT-KMIN[-bin].log
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O; L=${N:-once3}-$1-$2${4:+-$4}.log; [ -n "$4" ] && export REAL=/srv/dev-bulk/builds/hy41/ffn/rows/$4.bin
ROWS_SFX=_o REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 850 /srv/dev/projects/irongate/sim/forecast $O/onceprobe $O/${N:-once3} --only $1 --batch 1 --kmin $2 --kmax $3 > $L 2>&1; echo "rc $? $L"; grep -E "real|CHECK|_rows_|rror" $L | cut -c1-170
