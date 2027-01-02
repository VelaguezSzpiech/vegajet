#!/bin/bash
# replayb.sh   the whole program of hy41_prefill_attend_probe on the CPU: every kernel computed, every address checked, every result against today's bits
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/a64b; cd $R/split/work/attend
{ date; tail -1 /srv/dev/projects/irongate/sim/VERSIONS; (cd $O && sha256sum -c SHA256SUMS)
SIM=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/sim.sh timeout 10000 /srv/dev/projects/irongate/sim/forecast $O/attend_probe $O/mod; echo "rc=$?"; date; } > replayb.log 2>&1
