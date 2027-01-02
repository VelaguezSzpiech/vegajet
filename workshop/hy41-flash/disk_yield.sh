#!/bin/bash
# disk_yield.sh   Pauses our checksums and CPU reference runs while one of the DeepSeek team's disk and memory measurements holds the cards (agreed 2026-12-24 23:33).
J='["lane-clmri-new-","lane-cldraft-draft","lane-cldraft-rep2"]'   # prefixes, agreed 2026-12-25 00:20
mine(){ pgrep -u "$(id -u)" -x hy41_ref_dump; for p in $(pgrep -u "$(id -u)" -x sha256sum); do case $(readlink /proc/$p/cwd) in *hy4.1-flash-iq3_s*) echo $p;; esac; done; }
go(){ for p in $(mine); do kill -CONT $p 2>/dev/null; done; }; trap 'go; exit' EXIT TERM INT; was=0
while :; do
  n=$(timeout 10 gpuq status 2>/dev/null | python3 -I -c 'import json,sys
print(sum(1 for j in json.load(sys.stdin)["jobs"] if str(j.get("purpose")).startswith(tuple(json.loads(sys.argv[1]))) and j.get("state")!="waiting"))' "$J" 2>/dev/null)
  if [ "${n:-0}" -gt 0 ]; then for p in $(mine); do kill -STOP $p 2>/dev/null; done; [ $was = 0 ] && echo "$(date +%T) paused"; was=1
  elif [ $was = 1 ]; then go; echo "$(date +%T) continued"; was=0; fi
  sleep 2
done
