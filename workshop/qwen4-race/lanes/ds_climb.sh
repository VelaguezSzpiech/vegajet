#!/bin/bash
# ds_climb.sh LANE [ROUNDS]: climb.sh with DeepSeek through opencode (user order 2026-12-26). One continuing session per lane, plain model only, never a -fast one. Stops at STATUS BLOCKED or when lanes/STOP exists.
B=/srv/dev/projects/qwen4-race/lanes; L=$1; N=${2:-60}; W=$B/$L/work; [ -d $B/$L/src ] || exit 2; cd $B/$L || exit 1
exec 9>$W/.lock; flock 9; export TMPDIR=$W/tmp PATH=$B/bin:$PATH VJ_LANE=qwen4-$L; short=0
i=$(ls $W/ds*.log 2>/dev/null | wc -l)
for k in $(seq $N); do [ -e $B/STOP ] && break; i=$((i+1)); rm -f $W/STATUS; t0=$(date +%s)
  nice -n 10 timeout -k 20 5400 env HOME=$HOME $HOME/.opencode/bin/opencode run --auto --archived --standalone -m opencode-go/deepseek-v4.1-flash -s ses_qwen4ds$L \
    "$(cat $B/COMMON.md)

$(cat $B/CLIMB.md)

Your lane and its first list of ideas:
$(cat $W/prompt.txt)

ROUND $i, hill climbing. Read work/INBOX.md, $B/ACCESS.md, $B/LEARNINGS.md, $B/DEAD_ENDS.md and $B/SCORES.tsv, then take the next climb." </dev/null > $W/ds$i.log 2>&1 9>&-; rc=$?
  s=$(head -1 $W/STATUS 2>/dev/null); dt=$(($(date +%s)-t0)); echo "$(date +%H:%M) round $i rc=$rc ${dt}s ${s:-no status}" >> $W/rounds.log
  if [ $dt -lt 120 ] && tail -c 800 $W/ds$i.log | grep -qiE 'usage ?limit|rate.?limit|quota|\b429\b'; then echo "$(date +%H:%M) $L: account limit, waiting 20 minutes" | tee -a $W/rounds.log; sleep 1200; continue; fi
  case "$s" in BLOCKED*) break;; esac
  if [ $dt -lt 60 ]; then short=$((short+1)); [ $short -ge 3 ] && { echo "$L: three rounds under a minute"; tail -5 $W/ds$i.log | cut -c1-300; break; }; sleep 30; else short=0; fi
done; echo "== $L stopped"; tail -3 $W/rounds.log
