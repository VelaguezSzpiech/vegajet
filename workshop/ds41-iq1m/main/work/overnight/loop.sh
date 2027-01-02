#!/bin/bash
# overnight loop: status every 30 min without any model call; repairs what a script can repair and ends (which wakes the coordinator) only for the rest.
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; cd $R; H=$O/heartbeat.log; NEON="onelayer accept"
start(){ # LANE ENGINE
  [ -e $O/PAUSED ] && return
  for k in scope service; do systemctl --user stop ds41-lane-$1.$k 2>/dev/null; done; systemctl --user reset-failed ds41-lane-$1.scope ds41-lane-$1.service 2>/dev/null; rm -f $1/work/STATUS
  if [ $2 = neon ]; then systemd-run --user --collect -q --unit=ds41-start-$1-$(date +%s) --working-directory=$R bash -c "E=neon systemd-run --user --scope --collect -q --unit=ds41-lane-$1 -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n 19 ./pi-lane.sh $1 work >> $1/work/lane.out 2>&1 < /dev/null"  # detached: stopping this loop must not stop the lane
  else systemd-run --user --collect -q --unit=ds41-lane-$1 -p "CPUAffinity=0-8 12-20" --setenv=E=$2 -p MemoryMax=8G -p MemorySwapMax=0 -p Nice=19 -p StandardOutput=append:$R/$1/work/lane.out -p StandardError=append:$R/$1/work/lane.out $R/pi-lane.sh $1 work; fi
  echo $2 > $O/engine.$1; }
eng(){ cat $O/engine.$1 2>/dev/null || { [[ " $NEON " = *" $1 "* ]] && echo neon || echo ds; }; }
quota(){ # LANE STATUS: epoch of the quota reset named in the round log, plus 2 min; empty when the stop had another reason
  python3 -I - "$R/$1/work" "$2" <<'P'
import os,re,sys
m=re.search(r'see (round\d+\.log)',sys.argv[2]); f=os.path.join(sys.argv[1],m.group(1)) if m else ''
if os.path.exists(f):
    r=re.search(r'quota reached.*?Resets in (?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?',open(f,errors='replace').read()[-4000:])
    if r:
        d,h,mi,se=(int(x or 0) for x in r.groups()); print(int(os.path.getmtime(f))+d*86400+h*3600+mi*60+se+120)
P
}
while :; do next=$(($(date +%s)+1800))
  s=$(./overnight-status.sh); echo "$s" > $O/last-status.txt; wake=; did=
  [ -e $O/PAUSED ] && wake="disk guard paused the lanes: $(cat $O/PAUSED)"
  while read -r l st rest; do n=$(cat $O/rl.$l 2>/dev/null || echo 0)
    case $st in
      ALIVE) echo 0 > $O/rl.$l; echo 0 > $O/dead.$l;;
      RATE_LIMITED) echo $((n+1)) > $O/rl.$l;;
      BLOCKED) t=$(head -c 300 $l/work/STATUS); k=$(cksum <<<"$t")
        q=$(quota $l "$t"); if [ -n "$q" ]; then now=$(date +%s); echo $(($(cat $O/qw.$l 2>/dev/null || echo 0)+1)) > $O/qw.$l
          if [ $now -ge $q ]; then rm -f $O/qw.$l; start $l $(eng $l); did="$did quota-back:$l"
          elif [ $(cat $O/qw.$l) -gt 2 ] && [ $((q-now)) -gt 2700 ]; then o=neon; [ $(eng $l) = neon ] && o=ds; [ $(eng $l) = astra ] && o=astra; rm -f $O/qw.$l; start $l $o; did="$did moved:$l:$o"
          else did="$did waits-for-quota:$l:$(date -d @$q +%H:%M)"; [ $q -lt $next ] && next=$q; fi; continue; fi
        # only waiting for cards that are open again: restart; any other reason wakes the coordinator once
        if grep -qiE 'HOLD|latch|cards? (are )?down|CARDS_DOWN|queue closed|gpuq' <<<"$t" && [ ! -e $O/CARDS_DOWN ] && gpuq status | grep -q '"mode": "managed"' && [ "$k" != "$(cat $O/blk.$l 2>/dev/null)" ]; then echo "$k" > $O/blk.$l; start $l $(eng $l); did="$did unblocked:$l"
        elif [ "$k" != "$(cat $O/blkseen.$l 2>/dev/null)" ]; then echo "$k" > $O/blkseen.$l; wake="$wake; lane $l BLOCKED: $t"; fi;;
      DEAD) d=$(($(cat $O/dead.$l 2>/dev/null || echo 0)+1)); echo $d > $O/dead.$l
        if [ $d -gt 3 ]; then wake="$wake; lane $l died $d times in a row"; else start $l $(eng $l); did="$did restarted:$l"; fi;; esac
  done < <(echo "$s" | grep -E '^[a-z]+ +(ALIVE|DEAD|RATE_LIMITED|BLOCKED)')
  # a stopped rate-limited lane restarts after this pause of 30 min; a whole provider down for more than 2 checks moves its stalled lanes to the other
  up(){ for x in $NEON dspark dsdense dsmoe; do [ $(eng $x) = $1 ] && [ $(cat $O/rl.$x 2>/dev/null || echo 0) = 0 ] && return 0; done; return 1; }
  for l in $NEON dspark dsdense dsmoe; do n=$(cat $O/rl.$l 2>/dev/null || echo 0); [ $n -gt 0 ] || continue; e=$(eng $l); o=neon; [ $e = neon ] && o=ds
    act=$(systemctl --user is-active ds41-lane-$l.scope ds41-lane-$l.service | grep -c '^active')
    if [ $n -gt 2 ] && ! up $e && up $o; then start $l $o; echo 0 > $O/rl.$l; did="$did moved:$l:$o"
    elif [ $act = 0 ] && [ $n -gt 1 ]; then start $l $e; did="$did after-limit:$l"; fi; done
  while read -r _ p a; do k=$(pgrep -f "gpuq run .*--purpose $p( |$)" | head -1); [[ $p == lane-* && -n $k ]] && { kill -TERM $k; did="$did hung-job-ended:$p"; }; done < <(echo "$s" | grep '^HUNG')
  if [ ! -e $O/CARDS_DOWN ] && gpuq status | grep -q 'closed: HOLD'; then sleep 60; if gpuq status | grep -q 'closed: HOLD'; then gpuq recover >> $H 2>&1 || python3 -B /srv/dev/projects/gpuq-coordinator/hold_diagnose.py --release >> $H 2>&1 || wake="$wake; card queue is held and the recovery tools refuse"; did="$did hold-recovery"; fi; fi
  c=$(echo "$s" | awk '/commits \+/{for(i=1;i<=NF;i++) if($i=="commits") t+=substr($(i+1),2)} END{print t+0}')
  echo "$(date '+%m-%d %H:%M') $(echo "$s" | grep -c ALIVE) alive, +$c commits, $(echo "$s" | head -1 | cut -d: -f3-)${did:+;$did}${wake:+; WAKE $wake}" >> $H
  [ -n "$did" ] && echo "- $(date '+%H:%M') loop:$did" >> OVERNIGHT_REPORT.md
  [ -n "$ONCE" ] && { tail -1 $H; exit; }
  [ -n "$wake" ] && { echo "NEEDS THE COORDINATOR:${wake#;}"; exit 1; }
  z=$((next-$(date +%s))); sleep $((z<60?60:z)); done
