#!/bin/bash
# lane.sh LANE [ROUNDS] [EXTRA]: rounds of GPT-6.3 Astra on the SECOND Codex account through pi, until STATUS is READY or BLOCKED. One continuing session per lane.
B=/srv/dev/projects/qwen4-race/lanes; L=$1; N=${2:-3}; W=$B/$L/work; [ -d $B/$L/src ] || exit 2; cd $B/$L || exit 1
exec 9>$W/.lock; flock -n 9 || { echo "lane $L runs already"; exit 3; }
export TMPDIR=$W/tmp PATH=$B/bin:$PATH VJ_LANE=qwen4-$L; i=$(ls $W/round*.log 2>/dev/null | wc -l); s=
for k in $(seq $N); do i=$((i+1)); rm -f $W/STATUS; t0=$(date +%s)
  nice -n 10 timeout -k 20 5400 pi -p --session-dir $W/session --session-id qwen4-lane-$L --model openai-codex-2/gpt-6.3-astra --thinking ${T:-medium} --append-system-prompt $B/COMMON.md \
    "$(cat $W/prompt.txt)

ROUND $i. Read $B/LEARNINGS.md and $B/DEAD_ENDS.md again, and work/INBOX.md if it exists. Continue where you are. $3" </dev/null > $W/round$i.log 2>&1; rc=$?
  s=$(head -1 $W/STATUS 2>/dev/null); dt=$(($(date +%s)-t0)); echo "$(date +%H:%M) round $i rc=$rc ${dt}s ${s:-no status}" >> $W/rounds.log
  if tail -c 800 $W/round$i.log | grep -qiE 'usage limit|rate.?limit|quota'; then echo "$L: account limit: $(tail -c 300 $W/round$i.log)"; break; fi
  case "$s" in READY*|BLOCKED*) break;; esac
  [ $dt -lt 60 ] && { echo "$L ended after ${dt}s"; tail -5 $W/round$i.log | cut -c1-300; break; }
done; echo "== $L"; tail -3 $W/rounds.log; git -C src log --oneline c4c4d9c3..HEAD | head; head -60 $W/REPORT.md 2>/dev/null
