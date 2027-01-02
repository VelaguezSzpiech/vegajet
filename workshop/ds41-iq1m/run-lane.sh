#!/bin/bash
# run-lane.sh LANE [LAUNCHER]: Neon rounds with enforced checks and an audit before DONE counts. No permission-skipping flags.
R=/srv/dev/projects/ds41-iq1m; L=$1; A=${2:-agy}; case "$A" in agy|agy-plain) ;; *) exit 2;; esac; case "$L" in flow|attn|experts|astra) ;; *) exit 2;; esac
W=$R/$L/work; cd $W || exit 1; i=$(ls round*.log 2>/dev/null | wc -l); last=$((i+12)); fast=0; back=
ask(){ env HOME=$HOME $HOME/.local/bin/$A -p "$1" --model gemini-4-neon-high --mode auto --no-server --add-dir $R --add-dir /srv/dev/projects/strata-ref --add-dir /srv/dev-bulk/vj-ds41-swarm/math_engine_workers --add-dir /srv/dev-bulk/vj-ds41-swarm/repo/.agents --add-dir $HOME/.agents/skills; }
while [ $i -lt $last ]; do i=$((i+1)); t0=$(date +%s); rm -f STATUS; touch .round; sleep 1
  ask "$(cat prompt.txt $R/RULES-PROMPT.txt)$back" > round$i.log 2>&1; rc=$?; dt=$(( $(date +%s)-t0 )); s=$(head -1 STATUS 2>/dev/null)
  grep -q "no output produced" round$i.log && { echo "BLOCKED a tool was refused, see round$i.log" > STATUS; break; }
  if [ $dt -lt 120 ]; then fast=$((fast+1)); [ $fast -ge 2 ] && { echo "BLOCKED exits immediately, see round$i.log" > STATUS; break; }; continue; fi; fast=0; back=
  if c=$(bash $R/check-lane.sh $L 2>&1); then ok=pass; else ok=SENT-BACK; back=$'\nTHE RUNNER REJECTED YOUR LAST ROUND. Repair this first:\n'"$c"; fi
  echo "round $i rc=$rc ${dt}s checks=$ok $s" >> rounds.log; echo "$c" > check$i.txt
  case "$s" in BLOCKED*) break;; DONE*) [ $ok = pass ] || continue; rm -f AUDIT.md
    ask "Independent audit, read only except work/AUDIT.md. Apply $HOME/.agents/skills/agent-audit-loop/SKILL.md to branch iq1m/$L in $R/$L/src against $W/prompt.txt and the UPDATEs in $R/COMMON.md. Do not trust NOTES.md. No card runs, no network. Write $W/AUDIT.md with the VERDICT line last." > audit$i.log 2>&1
    tail -1 AUDIT.md 2>/dev/null | grep -q 'VERDICT: PASS' && break; back=$'\nThe independent audit did not pass. Read work/AUDIT.md and repair P0 and P1.';; esac
done; tail -8 rounds.log; cat STATUS
