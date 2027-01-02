#!/bin/bash
# What does a kernel gain when the first N bytes of its weights are already in level 2? Private copy of the simulator with SIM_PAR warm=BYTES. Forecast only.
S=/srv/dev-bulk/builds/hy41/plain2/sim; D=/srv/dev-bulk/builds/hy41/q8; export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4
for w in ${*:-0 1000000 2000000 3000000 3600000}; do echo "== warm $w bytes"
SIM_PAR="{\"warm\": $w}" timeout 1500 taskset -c 0-3 $S/forecast $D/bin/sub_probe --gpu $D/hs/plain/vj_kfd_base.hsaco $D/hs/q8s_attn/q8s_attn.hsaco $D/hs/sub/vj_hy41_q8s_sub.hsaco 2>&1 | grep -E "^MEASURED|PASS|FAIL|rc="; done; echo end
