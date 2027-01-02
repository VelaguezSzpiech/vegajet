#!/bin/sh
# Second Astra, in place of Neon: rounds until STATUS says DONE or BLOCKED. Goes through pi: the codex CLI answered 'workspace is out of credits' on 2026-12-22.
W=/srv/dev/projects/qwen4-race/pi/work; cd "$W" || exit 1; fast=0; i=$(ls round*.log 2>/dev/null | wc -l); end=$((i+12))
while [ $i -lt $end ]; do i=$((i+1)); t0=$(date +%s); rm -f STATUS
  env HOME=$HOME $HOME/.local/bin/pi -p --no-session --model openai-codex/gpt-6.3-astra --thinking medium "$(cat prompt.txt)" > round$i.log 2>&1; rc=$?
  dt=$(( $(date +%s)-t0 )); echo "round $i rc=$rc ${dt}s $(head -1 STATUS 2>/dev/null)" >> rounds.log
  case "$(head -1 STATUS 2>/dev/null)" in DONE*|BLOCKED*) break;; esac
  [ $dt -lt 120 ] && fast=$((fast+1)) || fast=0; [ $fast -ge 2 ] && { echo "BLOCKED exits immediately, see round$i.log" > STATUS; break; }
done; cat rounds.log; tail -40 round$i.log
