#!/bin/bash
# sim.sh   waits (at most 90 min) for the probe, then simulates the k-row attention half against one row: window layer 30 and sparse layer 1. Logs sim-LAYER-POS.log
cd /srv/dev/projects/hy41-flash/mtp3/work/rm; O=/srv/dev-bulk/builds/hy41/mtp3
for i in $(seq 540); do [ -x $O/hy41_rm_probe ] && grep -q vj_hy41_rm.hsaco $O/mod/SHA256SUMS 2>/dev/null && break; sleep 10; done
[ -x $O/hy41_rm_probe ] || { echo "no probe: build failed or still waiting"; exit 1; }
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4
for c in "30 14" "1 14" "30 1200" "1 1200"; do set -- $c
  LAYER=$1 POS=$2 SUMMARY=$PWD/sim-$1-$2.json ../../../sim.sh timeout 1500 /srv/dev/projects/irongate/sim/forecast $O/hy41_rm_probe $O/mod > sim-$1-$2.log 2>&1; echo "layer $1 pos $2 rc=$?"
done
