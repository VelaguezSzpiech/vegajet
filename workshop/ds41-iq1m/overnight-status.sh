#!/bin/bash
# overnight-status.sh: compact state for the 30-minute check, at most 40 lines. Reads only, except its own "last seen" files.
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; mkdir -p $O/seen; cd $R
NEON="onelayer accept"; ALL="$NEON dspark dsdense dsmoe clmega clunlock clprefill" # user, 12-25 00:2x: 3 Astra, 3 DeepSeek, 1 Neon
echo "$(date '+%m-%d %H:%M') free: / $(df -BG --output=avail / | tail -1 | tr -dc 0-9) GB, /srv/dev $(df -BG --output=avail /srv/dev/ | tail -1 | tr -dc 0-9) GB$([ -e $O/PAUSED ] && echo ' LANES PAUSED (disk)')"
for l in $ALL; do u=; for k in scope service; do systemctl --user is-active -q ds41-lane-$l.$k && u=$k; done
  s=ALIVE; f=$(ls -t $l/work/round[0-9]*.log 2>/dev/null | head -1); t=$(tail -c 700 "$f" 2>/dev/null; a=$l/work/tmp/ask.out; [ $a -nt "$f" ] && tail -c 700 $a)
  if [ -z "$u" ]; then s=DEAD; [[ $(cat $l/work/STATUS 2>/dev/null) == BLOCKED* ]] && s=BLOCKED
  elif [ -z "$(find $l/work $l/src -not -path '*/.git/*' -type f -mmin -45 -print -quit 2>/dev/null)" ]; then s=DEAD; u="$u, no file change for 45 min"; fi
  [ $s != ALIVE ] || ! grep -qiE 'rate.?limit|RESOURCE_EXHAUSTED|quota (exceeded|reached)|usage limit' <<<"$t" || s=RATE_LIMITED
  [ $s != DEAD ] || [ -n "$u" ] || ! grep -qiE 'rate.?limit|RESOURCE_EXHAUSTED|quota (exceeded|reached)|usage limit' <<<"$t" || s=RATE_LIMITED
  h=$(git -C $l/src rev-parse HEAD); o=$(cat $O/seen/$l 2>/dev/null || echo $h); n=$(git -C $l/src rev-list --count --no-merges $o..$h 2>/dev/null || echo '?'); echo $h > $O/seen/$l
  printf '%-8s %-12s commits +%-3s %s\n' $l $s "$n" "${u:-stopped}"; done
echo "temps C (edge junction memory): $(for c in <pci-0c> <pci-45> <pci-48>; do h=$(ls -d /sys/bus/pci/devices/$c/hwmon/hwmon* 2>/dev/null | head -1); echo -n "$(for i in 1 2 3; do cat $h/temp${i}_input 2>/dev/null; done | awk '{printf "%d ", $1/1000}')| "; done)"
gpuq status 2>/dev/null | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception as e: print("QUEUE unreadable"); sys.exit()
j=d.get("jobs",[]); w=[x for x in j if x["state"]=="waiting"]; r=[x for x in j if x["state"]!="waiting"]
print("queue:",d.get("mode"),"waiting",len(w),"oldest",max([x["state_age_sec"] for x in w] or [0]),"s; running",", ".join("%s %ds"%(x["purpose"],x["state_age_sec"]) for x in r) or "none")
for x in r:
    if x["state_age_sec"]>x["max_sec"]+60 and x["state_age_sec"]>300: print("HUNG",x["purpose"],x["state_age_sec"])'
p=$(cat $O/seen/report 2>/dev/null || echo 0); n=$(wc -l < OVERNIGHT_REPORT.md); echo $n > $O/seen/report; tail -n +$((p+1)) OVERNIGHT_REPORT.md | tail -18 | cut -c1-220
