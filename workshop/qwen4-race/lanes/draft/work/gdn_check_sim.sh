#!/bin/bash
# builds the forecast probe and prints old and new; arguments: CHATS ROWS REPLAY RECORDS
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft; R=/srv/dev/opt/therock-7.12; cd /srv/dev/projects/qwen4-race/lanes/draft/src || exit 1
[ swarm-probe/gdn_check.cpp -ot $O/gdn_sim ] && [ ops/kernels/q4/vj_q4_gdn_check.hip -ot $O/gdn_sim ] || nice -n 19 $R/bin/hipcc -DSIM_LOG --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -I. -x hip -Wno-unused-value swarm-probe/gdn_check.cpp -o $O/gdn_sim -Wl,-rpath,$R/lib || exit 1
for H in 12 10; do echo "chats $1 rows $2 heads $H replay $3 records $4"; SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/gdn_sim $1 $2 $H $3 $4 2>&1 | grep -E "vj_|FAIL|matrix"; done
