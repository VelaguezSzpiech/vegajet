#!/bin/bash
# all five formats of the k-row gate/up kernels (lane ffn, live weight layout) on real weights: bits against the one-row kernel, time per launch. Newest simulator.
cd "$(dirname "$(readlink -f "$0")")"; B=/srv/dev-bulk/builds/hy41/ffn; F=/srv/dev/projects/irongate/sim
for l in 3 10 17 24 36; do
  TMPDIR=/srv/dev-bulk/builds/hy41/draft2 ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SUMMARY=$PWD/gu$l.json timeout 1500 ../../../sim.sh $F/forecast $B/rows/gu_probe $B/join/mod-next $B/rows/guc $B/rows/gu$l.bin > gu$l.log 2>&1; echo "rc $?" >> gu$l.log
done
