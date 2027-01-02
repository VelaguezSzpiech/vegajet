#!/bin/bash
# at 17:48:00Z stop admitting and end only this sprint's card jobs (lane spd)
S=$(dirname "$(readlink -f "$0")")
while [ $(date +%s) -lt $((1798393856-175)) ]; do sleep 15; done; mv $S/ADMIT $S/ADMIT.closed 2>/dev/null
for i in 1 2 3; do
  gpuq status | python3 -I -c 'import json,sys; [print(j.get("id")) for j in json.load(sys.stdin)["jobs"] if str(j.get("purpose","")).startswith("hy41-spd-") and j.get("state")=="waiting"]' | xargs -r -n1 gpuq cancel
  [ $(date +%s) -ge $((1798393856-20)) ] && pkill -INT -f 'gpuq run .*--purpose hy41-spd-'
  sleep 60
done
gpuq status
