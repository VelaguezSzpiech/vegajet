#!/bin/bash
# live_up.sh LOG [launcher flags]   starts the real launcher from prod/live, waits for READY
O=/srv/dev-bulk/builds/hy41/prod; l=$O/tmp/$1.log; shift; cd $O/live; VEGAJET_HY41_DIR=$O/live setsid nohup ./vegajet-hy41 --wait 3000 "$@" > $l 2>&1 & echo $! > $O/tmp/live.pid
for i in $(seq 190); do grep -qE '^READY|REFUSE|^STOP|gpuq: error|FATAL' $l && break; sleep 3; done; grep -E '^READY|REFUSE|^STOP|gpuq: error|FATAL' $l | cut -c1-250; pgrep -f 'python3 ./vegajet-hy41' > $O/tmp/live.pid
for b in 0c 45 48; do awk '{printf "%.3f GiB ",$1/2^30}' /sys/bus/pci/devices/0000:$b:00.0/mem_info_vram_used; done; echo
