#!/bin/bash
# pi -p sometimes stays open after its final answer. Ends such a process of our lanes: STATUS written, answer in the log, no change of either session or log for 45 s.
B=/srv/dev/projects/qwen4-race/lanes; exec 9>$B/.reaper.lock; flock -n 9 || exit 0
while sleep 15; do for l in attn draft moe mix xchg; do W=$B/$l/work
  g=$(ls -t $W/round*.log 2>/dev/null | head -1); s=$(ls -t $W/session/*.jsonl 2>/dev/null | head -1); [ -s "$W/STATUS" ] && [ -n "$g" ] && [ $(stat -c %s "$g") -gt 250 ] || continue
  now=$(date +%s); [ $((now-$(stat -c %Y "$g"))) -gt 45 ] && [ $((now-$(stat -c %Y "$s"))) -gt 45 ] || continue
  t=$(pgrep -f "^timeout -k 20 5400 pi -p --session-dir $W/session " | head -1); [ -n "$t" ] || continue
  echo "$(date +%T) $l: closed after its final answer"; kill $(pgrep -P $t)
done; done
