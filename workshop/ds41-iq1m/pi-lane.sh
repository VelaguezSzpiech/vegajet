#!/bin/bash
# pi-lane.sh LANE [brief|work|all]: DeepSeek V4.1 Flash 1214 (OpenCode Go, through pi) with the same access Astra and Neon had: no sandbox.
# E=neon runs the same rounds, rules and checks with Gemini Neon through agy (user, 2026-12-24 18:00: Neon along with DeepSeek).
# One continuing session per lane. all = briefing, then up to 60 work rounds; each is checked by check-lane.sh, DONE counts only after an audit.
R=/srv/dev/projects/ds41-iq1m; L=$1; mode=${2:-all}; [[ $L =~ ^[a-z0-9]+$ ]] && [ -d $R/$L/src ] || exit 2; W=$R/$L/work; E=${E:-ds}
# E=astra: GPT-6.3 Astra (Codex subscription) through pi, medium effort (user, 2026-12-24 23:3x: Astra lanes replace the Claude agents). Never through agy.
[ $E != astra ] || { M=openai-codex/gpt-6.3-astra; T=${T:-medium}; }
[ $E = neon ] || M=${M:-opencode-go/deepseek-v4.1-flash}; T=${T:-high}; export HOME=$HOME VJ_LANE=$L
mkdir -p $W/tmp $W/session; export TMPDIR=$W/tmp; cd $W || exit 1
SK=(); for d in $R/$L/src/.agents/skills /srv/dev-bulk/vj-ds41-swarm/repo/.agents/skills $HOME/.agents/skills $HOME/.claude/skills $HOME/.gemini/antigravity-cli/builtin/skills; do [ -d $d ] && SK+=(--skill $d); done
pack(){ bash $R/mk-index.sh; { echo "# STARTING CONTEXT. Read it all before acting. Files change: reread the original when in doubt."
  for f in $(cat skills.list) $R/RULES-PROMPT.txt $R/TOOLS-AND-LOGS.md $R/COMMON.md $R/GOAL.md $R/iq1s/STATUS.md /etc/workstation/GPUQ.md $R/$L/src/AGENTS.md $R/$L/src/.agents/skills/vegajet-workflow-and-mri/references/mri/playbook.md $R/gate/math_engine/docs/RAW_M1_TO_200_TOKS_AND_RC2_PLAYBOOK.md $R/gate/math_engine/docs/IRON_RULE_ARCHITECTURE_AND_MEGA_BUILD.md $R/$L/src/docs/kb/MEASURED_LESSONS.md $R/$L/src/docs/kb/DEAD_ENDS_SEED.md $R/gate/merge_gate.py $R/experts/src/proofs/iq-m6-f32v4/{PROOF.md,proof.json,p.json} $(find /srv/dev-bulk/vj-ds41-swarm/repo/.agents/skills -path "*references*" -name "*.md" | sort) $R/main/src/docs/kb/THEORY.md $R/main/src/docs/VJ_XRAY.md $R/iq1s/HANDOFF.md $R/card.sh $(cat context.list 2>/dev/null) $R/CARD-LOG.tsv $(ls -t $W/cards/*.log 2>/dev/null | head -4) $( [ "$E" = neon ] && echo $W/HANDOVER.md ) $W/UNDERSTANDING.md $W/TRIALS.md $W/INBOX.md $W/NOTES.md; do [ -r $f ] && { echo; echo "===== FILE $f"; case $f in */CARD-LOG.tsv) tail -60 $f;; */cards/*.log|*/TOOLS-AND-LOGS.md) grep -v 'manifest ok' $f | cut -c1-400 | tail -c 10000;; */INBOX.md|*/TRIALS.md) tail -c 14000 $f;; *) head -c 90000 $f;; esac; }; done; } > CONTEXT.md; for f in $R/COMMON.md $W/INBOX.md; do wc -c < $f > $W/.seen-$(basename $f); done; }
neon(){ # E=neon: Gemini Neon through plain agy, approval mode auto, a fresh conversation per round; it reads the context from files
  pack; $HOME/.local/bin/agy -p "$1

$(cat $R/RULES-PROMPT.txt)

START HERE, before acting. $W/CONTEXT.md holds the whole starting context (about 500 KB: skills, rules, tools and logs, all UPDATEs, plan, your last card logs, UNDERSTANDING, TRIALS, INBOX, NOTES). Read your own NOTES.md, UNDERSTANDING.md, TRIALS.md and INBOX.md in $W, UPDATE 44 and later in $R/COMMON.md and $R/TOOLS-AND-LOGS.md in full, and use CONTEXT.md to look up the rest. You work in $W; your source tree is $R/$L/src. Card runs: VJ_LANE=$L $R/card.sh, in the foreground." --model ${M:-gemini-4-neon-high} --mode auto --no-server --add-dir $R --add-dir /srv/dev/projects/strata-ref --add-dir /srv/dev-bulk/vj-ds41-swarm --add-dir $HOME/.agents/skills 2>&1; }
Q=$R/main/work/overnight/neon-quota-until
DQ=$R/main/work/overnight/ds-quota-until
left(){ [ "$(date +%s)" -lt "$(cat $1 2>/dev/null || echo 0)" ]; } # quota file still in force
pick(){ # DeepSeek used up: Neon does the round; both used up: wait for the Neon reset instead of failing round after round
  [ "$E" != astra ] || return; left $DQ || return; E=neon; M=; while left $Q && left $DQ; do echo "[runner] both quotas used up, waiting until $(date -d @$(cat $Q) +%H:%M)"; sleep 300; done; }
ask(){ # while the Neon quota is used up DeepSeek stands in with Neon's work as handover; Neon continues in the first round after the reset
  local E=$E; pick
  if [ "$E" = neon ] && [ "$(date +%s)" -ge "$(cat $Q 2>/dev/null || echo 0)" ]; then neon "$2" | tee $W/tmp/neon.out; local r=${PIPESTATUS[0]}
    local u=$(tail -c 1500 $W/tmp/neon.out | sed -nE 's/.*quota reached.*Resets in (([0-9]+)d)?(([0-9]+)h)?(([0-9]+)m)?(([0-9]+)s)?.*/\2 \4 \6 \8 /p' | head -1); [ -n "$u" ] || return $r
    u=$(tail -c 1500 $W/tmp/neon.out | sed -nE 's/.*Resets in ([0-9dhms]+).*/\1/p' | head -1 | sed -E 's/([0-9]+)d/\1*86400+/;s/([0-9]+)h/\1*3600+/;s/([0-9]+)m/\1*60+/;s/([0-9]+)s/\1+/'); echo $(( $(date +%s) + ${u}120 )) > $Q; fi
  pick; if [ "$E" = neon ] && ! left $Q; then neon "$2"; return; fi
  if [ "$E" = neon ]; then echo "[runner] Neon quota used up until $(date -d @$(cat $Q) +%H:%M), DeepSeek stands in"; python3 -I $R/handover.py $L; ds "standin-$L" "YOU STAND IN FOR NEON in this lane until its quota is back. work/HANDOVER.md, also in your starting context, holds its commits, its uncommitted code and its last conversations. Continue exactly there: first finish and prove the open change, keep what works, do not repeat measured trials and do not discard uncommitted code. Commit every proven step on this branch and keep NOTES.md and TRIALS.md so that Neon can take over at any time.

$2"; return; fi; ds "$1" "$2"; }
ds(){ local M=${M:-opencode-go/deepseek-v4.1-flash}; pack; for n in $(seq 30); do $HOME/.local/bin/pi -p --session-dir $W/session --session-id "$1" --model $M --thinking $T "${SK[@]}" --append-system-prompt $W/CONTEXT.md "$2" 2>&1 | tee $W/tmp/ask.out; rc=${PIPESTATUS[0]}
  local u=$(tail -c 1500 $W/tmp/ask.out | sed -nE 's/.*GoUsageLimitError.*resets in ([0-9dhm ]+)\).*/\1/p' | tail -1); [ -n "$u" ] && { u=$(sed -E 's/ //g;s/([0-9]+)d/\1*86400+/;s/([0-9]+)h/\1*3600+/;s/([0-9]+)m/\1*60+/' <<<"$u"); echo $(( $(date +%s) + ${u}300 )) > $DQ; return $rc; }
  tail -c 600 $W/tmp/ask.out | grep -qiE 'usage limit has been reached' && { echo "[runner] Codex limit reached, waiting 20 minutes"; sleep 1200; continue; }
  tail -c 600 $W/tmp/ask.out | grep -q rate_limit_error || return $rc; echo "[runner] rate limit, waiting"; sleep $((90+RANDOM%90)); done; return $rc; }
brief(){ ask lane-$L "$(cat prompt.txt)

FIRST ROUND: get to know the project. Look at the MRI logs, card logs, tools, skills and sources that matter for your part, as widely as you need. No code changes and no builds yet. Then write work/UNDERSTANDING.md (about 100 lines, numbers with file:line): where your part sits in a draft step; your blocks by MEASURED time with lower bounds and the arithmetic; dead ends and traps that touch you; the exact working commands for an Iron Rule proof, the strict, compiler and merge gates and a kernel build; your own plan, best ideas first, with forecast and what would refute each; what is unclear or looks wrong in the project." > brief.log 2>&1; echo "brief rc=$?" | tee -a rounds.log; }
work(){ i=$(ls round*.log 2>/dev/null | wc -l); last=$((i+60)); fast=0; back=
for k in $(seq 80); do gpuq status 2>/dev/null | grep -q '"purpose": *"iq1m-' || break; sleep 15; done # no builds during the timing run of S
while [ $i -lt $last ]; do i=$((i+1)); t0=$(date +%s); rm -f STATUS; touch .round; sleep 1
  ask lane-$L "$(cat prompt.txt)

WORK ROUND $i. Continue from where you are; INBOX.md and the last UPDATEs in COMMON.md may have news: read their ends first and apply them. During the round card.sh prints whatever is new; you can also call /srv/dev/projects/ds41-iq1m/news.sh $L yourself, about every ten minutes. Build, run it on the cards with card.sh, read the result, improve, repeat. Keep going through many such cycles in this one round.$back" > round$i.log 2>&1; rc=$?; dt=$(( $(date +%s)-t0 )); s=$(head -1 STATUS 2>/dev/null)
  if [ $dt -lt 60 ]; then fast=$((fast+1)); [ $fast -ge 2 ] && { echo "BLOCKED exits immediately, see round$i.log" > STATUS; break; }; continue; fi; fast=0; back=
  if c=$(bash $R/check-lane.sh $L 2>&1); then ok=pass; else ok=SENT-BACK; back=$'\nTHE RUNNER REJECTED YOUR LAST ROUND. Repair this first:\n'"$c"; fi
  echo "round $i $E rc=$rc ${dt}s checks=$ok $s" >> rounds.log; echo "$c" > check$i.txt
  case "$s" in BLOCKED*) break;; DONE*) [ $ok = pass ] || continue; rm -f AUDIT.md
    ask audit-$L-$i "Independent audit, read only except work/AUDIT.md. Apply $HOME/.agents/skills/agent-audit-loop/SKILL.md to branch iq1m/$L in $R/$L/src against $W/prompt.txt. Do not trust NOTES.md; read the card logs in $W/cards. Write $W/AUDIT.md with the VERDICT line last." > audit$i.log 2>&1
    tail -1 AUDIT.md 2>/dev/null | grep -q 'VERDICT: PASS' && break; back=$'\nThe independent audit did not pass. Read work/AUDIT.md and repair P0 and P1.';; esac
done; tail -8 rounds.log; cat STATUS; }
case $mode in brief) brief;; work) work;; all) brief; [ -s UNDERSTANDING.md ] && work || echo "no UNDERSTANDING.md, see brief.log";; *) exit 2;; esac
