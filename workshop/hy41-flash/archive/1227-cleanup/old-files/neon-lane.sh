#!/bin/bash
# neon-lane.sh LANE [ROUNDS]: Gemini Neon (agy) works in one lane; same rounds and checks as ds-lane.sh, a fresh conversation per round.
R=/srv/dev/projects/hy41-flash; L=$1; N=${2:-30}; [[ $L =~ ^[a-z0-9]+$ ]] && [ -d $R/$L/src ] || exit 2; W=$R/$L/work; export HOME=$HOME VJ_LANE=$L; mkdir -p $W/tmp $W/session; export TMPDIR=$W/tmp; cd $W || exit 1
SK=(); for d in $R/$L/src/.agents/skills $HOME/.agents/skills; do [ -d $d ] && SK+=(--skill $d); done
back=; fast=0
for i in $(seq $N); do touch .round; sleep 1; t0=$(date +%s); rm -f STATUS
  { echo "# STARTING CONTEXT, read it all before acting"; for f in $R/COMMON.md /etc/workstation/GPUQ.md $R/card.sh $R/$L/src/AGENTS.md $R/$L/src/docs/kb/MEASURED_LESSONS.md $R/$L/src/docs/kb/DEAD_ENDS_SEED.md $R/gate/math_engine/SKILL.md $R/gate/merge_gate.py $R/$L/src/.agents/skills/vegajet-workflow-and-mri/references/mri/playbook.md $(cat context.list 2>/dev/null) NOTES.md TRIALS.md INBOX.md; do [ -r $f ] && { echo; echo "===== FILE $f"; cat $f; }; done; } > CONTEXT.md
  $HOME/.local/bin/agy -p "$(cat prompt.txt)

START HERE, before acting: read NOTES.md, TRIALS.md and INBOX.md in $W, $R/COMMON.md in full, $R/TARGETS.md and $HOME/.agents/skills/irongate-loop/SKILL.md. $W/CONTEXT.md holds the whole starting context, look the rest up there. You work in $W, your source tree is $R/$L/src. Card runs only through VJ_LANE=$L $R/card.sh, detached (COMMON.md, CRASH section, point 8).

WORK ROUND $i. Continue from NOTES.md, apply INBOX.md first. Build, test, read the result, improve, repeat, many cycles in one round. Before you end: commit, update NOTES.md and TRIALS.md. Write DONE or BLOCKED <reason> to work/STATUS only when true.$back" --model gemini-4-neon-high --mode auto --no-server --add-dir $R --add-dir $HOME/.agents/skills --add-dir /srv/dev-bulk/builds/hy41 > round$i.log 2>&1; rc=$?
  if grep -qE 'rate_limit_error|quota reached' <(tail -c 1500 round$i.log); then echo "round $i rate limit" >> rounds.log; sleep 600; continue; fi
  dt=$(( $(date +%s)-t0 )); if [ $dt -lt 60 ]; then fast=$((fast+1)); echo "round $i rc=$rc only ${dt}s" >> rounds.log; [ $fast -ge 3 ] && exit 1; sleep 60; continue; fi; fast=0; back=
  p=; [ "$(git -C $R/$L/src log -1 --format=%ct)" -ge "$(stat -c %Y .round)" ] || [ -n "$(find cards -name '*.log' -newer .round | head -1)" ] || p="no new commit and no card run. "
  [ NOTES.md -nt .round ] || p="${p}NOTES.md not updated. "; [ -z "$(git -C $R/$L/src status --porcelain -- core ops tools | grep -v '^??' | head -1)" ] || p="${p}uncommitted changes. "
  [ -n "$p" ] && back=$'\nYour last round was sent back: '"$p Repair this first."
  echo "$(date +%H:%M) round $i rc=$rc ${dt}s ${p:-ok} $(head -1 STATUS 2>/dev/null)" >> rounds.log; case "$(head -1 STATUS 2>/dev/null)" in DONE*) [ -z "$p" ] && exit 0;; BLOCKED*) back="$back"$'\nYou ended with BLOCKED. That does not end the loop: take the next CPU step or the next structural idea for the same target.';; esac
done
