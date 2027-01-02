#!/bin/bash
# night_watch.sh (rc=6 of prefill = planned end of a section, no event)   Ends (and so wakes the coordinator) on a card stop, a closed queue, a new READY-CARDS report or real-model result, a full disk, or after 40 minutes.
cd /srv/dev/projects/hy41-flash; end=$((SECONDS+2400)); bad=0
stops() { ls */work/NO-CARDS CARDS_DOWN 2>/dev/null | sort; }
ready() { for l in split draft balance prefill q8 core; do echo "$l $(grep -h '^#.*READY-CARDS\|^#.*READY-64\|^#.*READY-' $l/work/NOTES.md 2>/dev/null | md5sum | cut -c1-8)"; done; }
runs() { awk -F'\t' '($2=="synth"||$2=="core"||$2=="draft"||$2=="prefill"||$2=="split") && $5!="rc=queue" && $5!="rc=cancelled" && !($2=="prefill" && $5=="rc=6")' CARD-LOG.tsv | wc -l; }
s0=$(stops); r0=$(ready); n0=$(runs)
while [ $SECONDS -lt $end ]; do sleep 20
  s=$(stops); n=$(comm -13 <(echo "$s0") <(echo "$s")); [ -n "$n" ] && { echo "CARD STOP: $n"; head -c 400 $n; exit; }
  r=$(ready); n=$(comm -13 <(echo "$r0" | sort) <(echo "$r" | sort) | grep -v d41d8cd9); [ -n "$n" ] && { echo "NEW READY REPORT: $n"; exit; }
  [ "$(runs)" -gt $n0 ] && { echo "NEW RESULT:"; tail -3 CARD-LOG.tsv | cut -f1-5; exit; }
  if gpuq status 2>/dev/null | grep -q '"mode": *"closed'; then bad=$((bad+1)); [ $bad -ge 9 ] && { echo "QUEUE CLOSED for 3 minutes"; exit; }; else bad=0; fi
  a=$(df --output=avail -BG /srv/dev /srv/dev-bulk | tail -2 | tr -dc "0-9\n" | sort -n | head -1); [ "$a" -lt 8 ] && { echo "DISK LOW ${a}G"; exit; }
done; echo "40 minutes without an event"
