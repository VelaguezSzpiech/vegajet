#!/bin/bash
# registered RAM probe, 1 GiB then 38 GiB; stops at the first failure and returns it
cd "$(dirname "$0")"; set -o pipefail; ts(){ while IFS= read -r l; do printf '%s %s\n' "$(date +%T.%1N)" "$l"; done; }
for g in 32 36; do date +"%T start $g GiB"; gpuq run --cards 0,1,2 --wait 45 --max-sec 170 --purpose iq1m-ram-stall-$g -- env VJ_ALLOW_GPU=1 "$PWD/stall" $g 2>&1 | ts || { echo "FAILED at $g GiB"; exit 1; }; free -g | sed -n 2,3p; [ $g = 32 ] && sleep 40; done; echo ALL PASS
