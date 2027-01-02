#!/bin/bash
# sim.sh NAME PAIRS ARM... : hy41_down_probe on the CPU (irongate/sim), or on the card when NAME is card
set -eu
n=$1; shift; H=/srv/dev-bulk/builds/hy41/attn/down
export HY41_BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4
[ "$n" = card ] && exec stdbuf -oL $H/bin/hy41_down_probe $H/hs "$@"
rm -rf $H/tr/$n; export ITERS=1 ROUNDS=1 POOL=${POOL:-16} SIM_TRACES=$H/tr/$n SUMMARY=/srv/dev/projects/hy41-flash/attn/work/down/$n.json
exec $H/sim2/forecast $H/bin/hy41_down_probe $H/hs "$@"
