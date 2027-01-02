#!/bin/bash
# sim.sh   merged products out and ffn_out (k = 1 to 4) against the one-row kernels on real weights: bits and time, newest simulator, objects of my engine folder
cd "$(dirname "$(readlink -f "$0")")"; B=/srv/dev-bulk/builds/hy41/ffn; F=/srv/dev/projects/irongate/sim
for l in 14 9; do
  TMPDIR=/srv/dev-bulk/builds/hy41/draft2 ONLY="out ffn_out ffn out" ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SUMMARY=$PWD/real$l.json timeout 1500 ../../../sim.sh $F/forecast $B/rows/probe $B/join/mod-next $B/rows/run-walk/mod $B/rows/real$l.bin > real$l.log 2>&1; echo "rc $?" >> real$l.log
done
