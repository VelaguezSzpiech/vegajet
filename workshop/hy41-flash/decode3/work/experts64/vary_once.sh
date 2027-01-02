#!/bin/bash
# vary_one.sh   number of groups of the one launch, SIMULATED only
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/once
while pgrep -f "one_probe $O/mod" >/dev/null; do sleep 2; done
for v in 20:0u:300 30:0d:300 30:0d:360 20:0u:360 30:0u:240 30:0u:300; do IFS=: read -r l s g <<< $v; ONEGX=$g SIM=$s VJ_VA_SLIDE=1 VJ_GPU_DEVICES=0 SIM_WORKERS=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O PYTHONDONTWRITEBYTECODE=1 $R/sim.sh timeout 1500 /srv/dev/projects/irongate/sim/forecast $O/var_probe $O/mod $O/wide.bin $O/tiles.txt $l > $O/var.log 2>&1; echo "$v $(grep -hE '^SIMULATED|FAILED' $O/var.log | cut -c1-120)"; done
