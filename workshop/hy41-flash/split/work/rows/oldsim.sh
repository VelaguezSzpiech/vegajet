#!/bin/bash
# oldsim.sh FMT KMIN KMAX [REALBIN]   today's modules (draft2/eng9) on the same layers and routes as oncesim.sh
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O; L=old-$1-$2${4:+-$4}.log; [ -n "$4" ] && export REAL=/srv/dev-bulk/builds/hy41/ffn/rows/$4.bin
REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 850 /srv/dev/projects/irongate/sim/forecast $O/onceprobe /srv/dev-bulk/builds/hy41/draft2/eng9/mod --only $1 --batch 1 --kmin $2 --kmax $3 > $L 2>&1; echo "rc $? $L"; grep -E "_rows_[0-9_]+ |rror|FAIL" $L | grep -v manifest | cut -c1-170
