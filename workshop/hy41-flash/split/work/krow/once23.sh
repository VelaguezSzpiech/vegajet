#!/bin/bash
# once23.sh   gate/up today against @once at 2 and 3 rows, same routes (simulator)
cd /srv/dev/projects/hy41-flash/split/work/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O REPS=1 SIM_WORKERS=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1
for f in 23:gu36 21:gu24 22:gu10 16:gu3 18:gu17; do b=${f#*:} f=${f%:*}; export REAL=/srv/dev-bulk/builds/hy41/ffn/rows/$b.bin
 for v in old new; do S=; M=/srv/dev-bulk/builds/hy41/draft2/eng9/mod; [ $v = new ] && S=_o M=/srv/dev-bulk/builds/hy41/draft2/eng14/mod
 echo "== $f $v"; ROWS_SFX=$S timeout 850 /srv/dev/projects/irongate/sim/forecast $O/onceprobe $M --only $f --batch 1 --kmin 2 --kmax 3 2>&1 | grep -E "_rows_[0-9_]+[ o]|rror|FAIL" | grep -v manifest | cut -c1-170; done; done
