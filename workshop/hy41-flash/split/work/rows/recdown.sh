#!/bin/bash
# recdown.sh   traces of ffn's down for 1 to 4 rows (real layers)
cd /srv/dev/projects/hy41-flash/split/work/rows; R=/srv/dev-bulk/builds/hy41/ffn/rows; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
SIM_TRACES=$O/tr/down ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 /srv/dev/projects/irongate/sim/forecast $R/run-walk/down_probe /srv/dev-bulk/builds/hy41/ffn/join/mod-next $R/run-walk/down $R/down24.bin $R/down12.bin $R/down5.bin > down.log 2>&1; echo done $?
