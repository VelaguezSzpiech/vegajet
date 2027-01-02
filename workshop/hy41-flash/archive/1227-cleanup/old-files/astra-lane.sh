#!/bin/bash
# astra-lane.sh LANE [ROUNDS]: GPT-6.3 Astra (Codex subscription, through pi) works in one lane; P=provider (openai-codex or openai-codex-2). Same checks as ds-lane.sh.
export PI_CODEX_FAST=1   # fast mode (owner, 2026-12-25): ~/.pi/agent/extensions/codex-fast.js sends service_tier=priority
R=/srv/dev/projects/hy41-flash; L=$1; N=${2:-30}; [[ $L =~ ^[a-z0-9]+$ ]] && [ -d $R/$L/src ] || exit 2; W=$R/$L/work; export HOME=$HOME VJ_LANE=$L; mkdir -p $W/tmp $W/session; export TMPDIR=$W/tmp; cd $W || exit 1
SK=(); for d in $R/$L/src/.agents/skills $HOME/.agents/skills; do [ -d $d ] && SK+=(--skill $d); done
back=; fast=0
for i in $(seq $N); do touch .round; c0=$(cat CLIMB.tsv 2>/dev/null | wc -l); sleep 1; t0=$(date +%s); rm -f STATUS
  { echo "# STARTING CONTEXT, read it all before acting"; for f in $R/COMMON.md /etc/workstation/GPUQ.md $R/card.sh $R/$L/src/AGENTS.md $R/$L/src/docs/kb/MEASURED_LESSONS.md $R/$L/src/docs/kb/DEAD_ENDS_SEED.md $R/gate/math_engine/SKILL.md $R/gate/merge_gate.py $R/$L/src/.agents/skills/vegajet-workflow-and-mri/references/mri/playbook.md $(cat context.list 2>/dev/null) NOTES.md TRIALS.md INBOX.md; do [ -r $f ] && { echo; echo "===== FILE $f"; cat $f; }; done; } > CONTEXT.md
  $HOME/.local/bin/pi -p --session-dir $W/session --session-id hy41-astra-$L --model ${P:-openai-codex}/gpt-6.3-astra --thinking medium "${SK[@]}" --append-system-prompt $W/CONTEXT.md "$(cat prompt.txt)

WORK ROUND $i. Continue from NOTES.md, apply INBOX.md first. Build, test, read the result, improve, repeat, many cycles in one round. Before you end: commit, update NOTES.md and TRIALS.md. Write DONE or BLOCKED <reason> to work/STATUS only when true.$back" > round$i.log 2>&1; rc=$?
  if grep -qiE "rate_limit|usage.?limit" <(tail -c 600 round$i.log); then echo "round $i rate limit" >> rounds.log; sleep 600; continue; fi
  dt=$(( $(date +%s)-t0 )); if [ $dt -lt 60 ]; then fast=$((fast+1)); echo "round $i rc=$rc only ${dt}s" >> rounds.log; [ $fast -ge 3 ] && exit 1; sleep 60; continue; fi; fast=0; back=
  p=; [ "$(git -C $R/$L/src log -1 --format=%ct)" -ge "$(stat -c %Y .round)" ] || [ -n "$(find cards -name '*.log' -newer .round | head -1)" ] || p="no new commit and no card run. "
  [ NOTES.md -nt .round ] || p="${p}NOTES.md not updated. "; [ -z "$(git -C $R/$L/src status --porcelain -- core ops tools | grep -v '^??' | head -1)" ] || p="${p}uncommitted changes. "
  if [ -f CLIMB.tsv ]; then c1=$(wc -l < CLIMB.tsv); [ $((c1-c0)) -ge 10 ] || p="${p}only $((c1-c0)) scored variants in CLIMB.tsv, at least 10 are asked. "; fi
  [ -n "$p" ] && back=$'\nYour last round was sent back: '"$p Repair this first."
  echo "$(date +%H:%M) round $i rc=$rc ${dt}s ${p:-ok} $(head -1 STATUS 2>/dev/null)" >> rounds.log; case "$(head -1 STATUS 2>/dev/null)" in DONE*) [ -z "$p" ] && exit 0;; BLOCKED*) back="$back"$'\nYou ended with BLOCKED. That does not end the loop: take the next CPU step or the next structural idea for the same target.';; esac
done
