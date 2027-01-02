#!/bin/bash
# replay.sh   the whole card program on the CPU, simulator with one thread: every kernel is computed, every address checked, every result against double. Log replay.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/p128; W=$R/split/work/prefill128; cd $W
{ date; tail -1 /srv/dev/projects/irongate/sim/VERSIONS; (cd $O && sha256sum -c SHA256SUMS); 
SIM=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/sim.sh timeout 10000 /srv/dev/projects/irongate/sim/forecast $O/diag_probe $O/mod $O/layer30.bin; echo "rc=$?"; date; } > replay.log 2>&1
