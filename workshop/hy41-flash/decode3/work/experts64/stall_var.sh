#!/bin/bash
# lines_once.sh [LAYER:BATCH ...]   64-byte lines of the expert weights, one launch against the approved four, counted in a replay by simcount.sh's copy
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/once; D=/srv/dev-bulk/builds/hy41/decode3/simcount
for l in ${@:-20:0u 20:0d 3:0u 3:0d 10:0u 10:0d 17:0u 17:0d 30:0u 30:0d}; do f=$O/${TAG:-}stall_${l%:*}_${l#*:}.log
{ date; (cd $O && sha256sum -c SHA256SUMS); SIM=${l#*:} VJ_VA_SLIDE=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/heavy.sh timeout 590 $D/forecast ${PROBE:-$O/one_probe} $O/mod $O/one.bin $O/tiles.txt ${l%:*}; echo "rc=$?"; date; } > $f 2>&1; done
