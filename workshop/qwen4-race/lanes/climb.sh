#!/bin/bash
# climb.sh LANE [ROUNDS]: hill climbing without end, Astra on the second Codex account, fast tier. One continuing session per lane. Stops at STATUS BLOCKED or when lanes/STOP exists.
B=/srv/dev/projects/qwen4-race/lanes; L=$1; N=${2:-60}; W=$B/$L/work; [ -d $B/$L/src ] || exit 2; cd $B/$L || exit 1
exec 9>$W/.lock; flock 9; export TMPDIR=$W/tmp PATH=$B/bin:$PATH VJ_LANE=qwen4-$L PI_CODEX_FAST=1; short=0
i=$(ls $W/round*.log 2>/dev/null | wc -l)
for k in $(seq $N); do [ -e $B/STOP ] && break; i=$((i+1)); rm -f $W/STATUS; t0=$(date +%s)
  nice -n 10 timeout -k 20 5400 pi -p --session-dir $W/session --session-id qwen4-lane-$L --model openai-codex-2/gpt-6.3-astra --thinking ${T:-medium} --append-system-prompt $B/COMMON.md \
    "$(cat $B/CLIMB.md)

Your lane and its first list of ideas:
$(cat $W/prompt.txt)

ROUND $i, hill climbing. Read work/INBOX.md, $B/ACCESS.md, $B/LEARNINGS.md, $B/DEAD_ENDS.md and $B/SCORES.tsv, then take the next climb." </dev/null > $W/round$i.log 2>&1 9>&-; rc=$?
  s=$(head -1 $W/STATUS 2>/dev/null); dt=$(($(date +%s)-t0)); echo "$(date +%H:%M) round $i rc=$rc ${dt}s ${s:-no status}" >> $W/rounds.log
  if tail -c 800 $W/round$i.log | grep -qiE 'usage limit|rate.?limit|quota'; then echo "$(date +%H:%M) $L: account limit, waiting 20 minutes" | tee -a $W/rounds.log; sleep 1200; continue; fi
  case "$s" in BLOCKED*) break;; esac
  if [ $dt -lt 60 ]; then short=$((short+1)); [ $short -ge 3 ] && { echo "$L: three rounds under a minute"; tail -5 $W/round$i.log | cut -c1-300; break; }; sleep 30; else short=0; fi
done; echo "== $L stopped"; tail -3 $W/rounds.log
