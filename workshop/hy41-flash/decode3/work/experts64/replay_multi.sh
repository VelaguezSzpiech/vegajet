#!/bin/bash
# replay_wide.sh LAYERS LOG BATCH(0u 0d 6u 6d)   the whole probe on the CPU with the real code objects: every address checked, every result compared
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/wide
{ date; grep -v '^#' /srv/dev/projects/irongate/sim/VERSIONS | tail -1; (cd $O && sha256sum -c SHA256SUMS)
SIM=$3 VJ_VA_SLIDE=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/heavy.sh timeout 590 /srv/dev/projects/irongate/sim/forecast $O/wide_probe $O/mod $O/wide.bin $O/tiles.txt $1; echo "rc=$?"; date; } > $O/$2 2>&1
