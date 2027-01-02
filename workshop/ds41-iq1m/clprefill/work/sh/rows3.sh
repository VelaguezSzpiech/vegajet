#!/bin/bash
# sh/rows.sh "R..." "NAME:TOK...": shared unpacking with R blocks of 64 rows per group against the old launch, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export TMPDIR=$PWD/tmp REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5
P=${P:-r}; for j in $2; do for r in $1; do o=${j%:*}; t=${j#*:}; f=sh/$P$r-$o-$t; RB=${RBX:-$r} ONLY=$o TOK=$t SUMMARY=$PWD/$f.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast ${BIN:-sh/fin2} pre36/mod sh/$P$r > $f.log 2>&1 </dev/null; echo "R=$r $o $t rc=$?"; grep -E "MEASURED|^dense|FAIL|vj_ds41_tile.*%" $f.log | cut -c1-160; done; done
