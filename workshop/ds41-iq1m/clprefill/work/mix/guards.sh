#!/bin/bash
# Guarded addresses of the six new launches: all must finish; with x one line too short every one must be stopped with its address
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_NOPAUSE=1 SIM_WORKERS=2 SIM_MEM_GB=2; F="systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 ../../../irongate/sim/forecast"
M=${1:-pre30/mod}; $F mix/guard $M 2>&1 | grep -E "launch done|guard|FAILED"
for k in gu_q1_0_mix gu_iq1s_mix gu_iq2xs_mix q5k_3072_cut q5k_2048_cut bf16_5120_k8; do echo "control $k: $(CUT=1 ONLY=$k $F mix/guard $M 2>&1 | grep FAILED | head -1 | cut -c1-150)"; done
