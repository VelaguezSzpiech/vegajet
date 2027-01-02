#!/bin/bash
# memlog.sh   One hour: lowest MemAvailable while no lane-* job holds all three cards, and our own use (asked for by the DeepSeek team, limit 4 GiB).
low=999999; top=0; end=$((SECONDS+3600))
while [ $SECONDS -lt $end ]; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); own=0
  for u in $(systemctl --user list-units --plain --no-legend 'hy41*' | awk '{print $1}' | grep -E 'service|slice'); do m=$(systemctl --user show $u -p MemoryCurrent --value); [[ $m =~ ^[0-9]+$ ]] && own=$((own+m/1048576)); done
  b=$(timeout 10 gpuq status 2>/dev/null | python3 -I -c 'import json,sys
print(sum(1 for j in json.load(sys.stdin)["jobs"] if str(j.get("purpose")).startswith("lane-") and len(j.get("cards",[]))==3 and j.get("state")!="waiting"))' 2>/dev/null)
  [ "$b" = 0 ] && [ $a -lt $low ] && low=$a; [ $own -gt $top ] && top=$own
  echo "$(date +%T) available=$a MiB held=$b own=$own lowest_between_runs=$low own_peak=$top" >> /srv/dev/projects/hy41-flash/MEMLOG; sleep 10
done; tail -1 /srv/dev/projects/hy41-flash/MEMLOG
