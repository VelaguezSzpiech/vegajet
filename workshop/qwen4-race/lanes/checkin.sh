#!/bin/bash
# checkin.sh: state of the five lanes on one screen
cd /srv/dev/projects/qwen4-race/lanes; date +%H:%M
for l in attn draft moe mix xchg; do
  r=stopped; flock -n $l/work/.lock true 2>/dev/null || r=running
  f=$(ls -t $l/work/session/*.jsonl $l/work/ds*.log $l/work/*.md 2>/dev/null | head -1); age=$(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || echo 0) ))
  echo "== $l $r, last activity ${age}s ago, $(git -C $l/src log --oneline c4c4d9c3..HEAD | wc -l) commits, $(git -C $l/src status --short | wc -l) open files, STATUS: $(head -1 $l/work/STATUS 2>/dev/null)"
  tail -1 $l/work/rounds.log 2>/dev/null; git -C $l/src log --format='  %h %s' c4c4d9c3..HEAD | head -3; find $l/work/REPORT.md -mmin -11 2>/dev/null
done
gpuq status 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print("queue:",d.get("mode"),[(j["state"],j.get("purpose")) for j in d["jobs"]][:8])'
df -h /srv/dev /srv/dev-bulk | awk 'NR>1{print $6,$4" free"}'; uptime | sed 's/.*load/load/'
