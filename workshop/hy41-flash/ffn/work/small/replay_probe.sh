#!/bin/bash
# replay_probe.sh cases|time LOG [MODDIR]   the whole probe on the CPU with the real code objects
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/ffn/smallw/probe
{ date; (cd $O && sha256sum -c SHA256SUMS)
SIM=$1 VJ_VA_SLIDE=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/sim.sh timeout 3000 /srv/dev/projects/irongate/sim/forecast $O/small_probe ${3:-$O/mod} $O/small.bin; echo "rc=$?"; } > $2 2>&1
