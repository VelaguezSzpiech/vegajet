#!/bin/bash
# card.sh -d "DESCRIPTION" [-c CARDS] [-t SEC] NAME -- COMMAND...   Card run for a lane: queue, heat guard, log, shared list of results.
# -c physical cards: default = the card with the shortest queue (never 1 = <pci-45> for lane prefill); at most one waiting job per lane, pack variants together; 0,1,2 for TP3 probes and the real model. -t: default 120, at most 180.
# -p PROOF or -m KIND is required (IronGate, 2026-12-25): -p slug[,slug] = speed test with proofs/SLUG/proof.json committed in the lane; -m trace|exact|load|"fix: reason" = no speed claim.
# NO SMALL TESTS (owner, 2026-12-25): trace, exact and load only for the whole model on three cards; one-card tests need -p with 200 us per step or more. Last column of CARD-LOG.tsv: seconds on the cards.
# After a failed run: card.sh explain NAME "cause and what was changed".
# -d is required (owner's rule): one plain sentence, what this run tests and why, 15 to 256 characters, no lane or kernel jargon, no secrets. Shown at http://127.0.0.1:7799.
# Log: LANE/work/cards/NAME.log. One line per run goes to CARD-LOG.tsv, which every lane reads.
R=/srv/dev/projects/hy41-flash; c=auto; t=120; desc=; proof=; kind=
if [ "$1" = explain ]; then L=${VJ_LANE:-$(pwd | sed -nE "s#^$R/([a-z0-9]+)/.*#\1#p")}; [[ $L =~ ^[a-z0-9]+$ ]] && [ -n "$2" ] && [ ${#3} -ge 20 ] || { echo 'card.sh explain NAME "cause and what was changed"'; exit 2; }; printf '%s\t%s\t%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $L "$2" "$3" >> $R/EXPLAINED.tsv; exit 0; fi
# card.sh live SECONDS WAIT -- SERVE.SH PORT CTX ..   the chat server for the owner (2026-12-27, order "one real user-facing launcher"): only serve.sh of the installed release or of prod/live. Same queue, stop files, heat guard
# (inside serve.sh, limits 72 C memory and 81 C junction), crash guard and CARD-LOG line as every run; not its limit of 180 s and not the evaluation of test runs.
if [ "$1" = live ]; then t=$2 wait=$3; [[ $t =~ ^[0-9]+$ && $wait =~ ^[0-9]+$ && $4 = -- ]] && [ $t -le 21600 ] || { echo "card.sh live SECONDS WAIT -- SERVE.SH PORT CTX"; exit 2; }; shift 4
  case $(readlink -f "$1") in /srv/dev/opt/vegajet-hy41/*/serve.sh|$MNT/coding/opt/vegajet-hy41/*/serve.sh|/srv/dev-bulk/builds/hy41/prod/live/serve.sh|"$(readlink -f /srv/dev-bulk)"/builds/hy41/prod/live/serve.sh) ;; *) echo "card.sh live: only the Hy4.1 server"; exit 2;; esac
  [ -z "$GPUQ_CARDS" ] || { echo "do not nest"; exit 2; }; for b in $R/CARDS_DOWN $R/prod/work/NO-CARDS; do [ -e $b ] && { echo "REFUSE: $(cat $b)"; exit 4; }; done
  b0=$(date +%s); trap : INT TERM HUP; gpuq run --exclusive --power-cap "${HY41_POWER_CAP:-175}" --wait $wait --max-sec $t --stop-on-disconnect $([ $t -gt 1800 ] && echo --campaign --reason hy41-live) --purpose hy41-live --desc "Live Hy4.1 Flash chat server for the owner, runs until it is stopped" -- "$@"; rc=$?; e=$(date +%s)
  printf '%s\t%s\t%s\tcards=0,1,2\trc=%s\t%s\t%s\t%s\tsec=%s\n' "$(date '+%m-%d %H:%M:%S')" live server $rc "$(cat "$(dirname "$1")/COMMIT" 2>/dev/null | head -1 | cut -c1-9)" "-" "-" $((e-b0)) >> $R/CARD-LOG.tsv
  k=$(journalctl -k --no-pager -o cat --since "@$b0" 2>/dev/null | grep -E 'amdgpu.*(page fault|GPU reset begin|preemption failed)'); [ -z "$k" ] || { echo "$(date '+%m-%d %H:%M:%S') live server: page fault, hang or reset of a card. Find the cause before the next start." | tee $R/prod/work/NO-CARDS; echo "$k" | grep -qE 'GPU reset begin|preemption failed' && echo "$(date '+%m-%d %H:%M:%S') closed for all lanes: card reset during the live server" > $R/CARDS_DOWN; }
  exit $rc; fi
while getopts d:c:t:p:m: o; do case $o in d) desc=$OPTARG;; p) proof=$OPTARG;; m) kind=$OPTARG;; c) c=$OPTARG;; t) t=$OPTARG;; *) exit 2;; esac; done; shift $((OPTIND-1))
n=$1; [ "$2" = -- ] || { sed -n 2,5p $0; exit 2; }; shift 2; L=${VJ_LANE:-$(pwd | sed -nE "s#^$R/([a-z0-9]+)/.*#\1#p")}
q=$(timeout 20 gpuq status 2>/dev/null | python3 -I -c '
import json,sys
L=sys.argv[1]
try: J=json.load(sys.stdin)["jobs"]
except Exception: print("0 0"); sys.exit()
w=sum(1 for j in J if j.get("state")=="waiting" and str(j.get("purpose","")).startswith("hy41-"+L+"-"))
n={k:sum(1 for j in J if k in j.get("cards",[])) for k in ((0,2) if L=="prefill" else (0,2,1))}
print(w, min(n,key=n.get))' "$L"); read -r w best <<< "${q:-0 0}"; [ $c = auto ] && c=$best
[ "${w:-0}" -lt 1 ] || { echo "lane $L already has a waiting card job: pack variants into one job (COMMON.md UPDATE 5)"; exit 5; }
[[ $L =~ ^[a-z0-9]+$ && $n =~ ^[A-Za-z0-9_.-]+$ && $c =~ ^[012](,[012])*$ && $t =~ ^[0-9]+$ ]] && [ $# -gt 0 ] && [ $t -le 180 ] || { echo "bad lane, name, cards, time or no command"; exit 2; }
[ ${#desc} -ge 15 ] && [ ${#desc} -le 256 ] || { echo 'missing -d "what this run tests and why": one plain sentence, 15 to 256 characters'; exit 2; }
# IronGate: a speed test names a committed proof, everything else says what it is; a failed run is explained before the next one
if [ -n "$proof" ]; then python3 -B $R/card_gate.py $L "$proof" || exit 7
elif ! [[ $kind =~ ^(trace|exact|load|fix:.{8,})$ ]]; then echo 'IronGate: add -p slug[,slug] for a speed test, or -m "trace|exact|load|fix: reason" for a run without a speed claim'; exit 7
elif [[ $kind != fix:* && $c != 0,1,2 ]]; then echo 'IronGate: no small tests. trace, exact and load are for the WHOLE model on -c 0,1,2. A one-card test needs -p SLUG (200 us per step or more, correctness checked in the same run) or -m "fix: reason"; correctness alone belongs on the CPU or into the next whole step of lane synth'; exit 7; fi
last=$(awk -F'\t' -v l=$L '$2==l{x=$3" "$5}END{print x}' $R/CARD-LOG.tsv); if [ -n "$last" ] && [ "${last#* }" != rc=0 ] && ! awk -F'\t' -v l=$L -v n="${last% *}" '$2==l&&$3==n{f=1}END{exit !f}' $R/EXPLAINED.tsv 2>/dev/null; then echo "IronGate: run ${last% *} of lane $L ended with ${last#* }. First: card.sh explain ${last% *} \"cause and what was changed\""; exit 7; fi
# module folder complete (12-25 13:11: a run was lost to a missing list): every --mod folder has SHA256SUMS and its files match
x=; for y in "$@"; do if [ "$x" = --mod ]; then [ -s "$y/SHA256SUMS" ] && (cd "$y" && awk '{print $1"  "$NF}' SHA256SUMS | timeout 60 sha256sum -c --quiet >/dev/null 2>&1) || { echo "IronGate: $y/SHA256SUMS is missing or its files do not match"; exit 6; }; fi; x=$y; done
# start-up fault (12-25 13:22, card 0, CPF, before any kernel; 10 s of pause did not help): every program on our runtime starts at another address
for y in "$@"; do if [ -f "$y" ] && [ -x "$y" ] && [ "$(head -c 4 "$y" | tail -c 3)" = ELF ] && grep -qa 'vegajet::kfd' "$y" && ! grep -qa VJ_VA_SLIDE "$y"; then echo "IronGate: $y has no VJ_VA_SLIDE. Merge hy41/synth dcc499d8 (core/kfd_runtime.cpp), rebuild; card.sh sets the switch itself"; exit 6; fi; done
# owner, 12-25 14:10: only the critical path uses the cards; one lane name per line in lanes.cards, kept by the coordinator
grep -qx "$L" $R/lanes.cards || { echo "PARKED: lane $L has no card time until drafted decode is measured (OPUS-LOOP.md, FOCUS). Do not queue, do not retry."; exit 8; }
# full loop (owner, 2026-12-25): loop.py knows the step of the lane and refuses a run whose predecessor is not evaluated
python3 -B $R/loop.py gate $L "${proof:--}" || exit 7
d=$R/$L/work/cards; mkdir -p $d; f=$d/$n.log; [ -e $f ] && { echo "$f exists: use a new name per run"; exit 2; }
if echo "$*" | grep -q '\.gguf'; then [ $c = 0,1,2 ] || { echo "the real model needs -c 0,1,2"; exit 2; }; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $a -ge 8 ] || { echo "only $a GiB of RAM free, the loader needs 8: try later"; exit 3; }; fi
[ -z "$GPUQ_CARDS" ] || { echo "do not nest"; exit 2; }
for b in $R/CARDS_DOWN $R/$L/work/NO-CARDS; do [ -e $b ] && { cat $b; exit 4; }; done
# Checks shared by all engines (2026-12-28): files, kernel lists, scripts, memory, queue open. 6 = repair the command, 75 = the queue is closed, not your fault
python3 -B /srv/dev/projects/vegajet-ops/vj check hy41 -c $c --wait 180 -- "$@" || exit $?
b0=; for k in 1 2 3 4; do gpuq run --cards $c --wait 3600 --max-sec $t --stop-on-disconnect --purpose hy41-$L-$n --desc "$desc" -- bash -c 'for b in "$1/CARDS_DOWN" "$2/NO-CARDS"; do [ -e "$b" ] && { cat "$b"; exit 4; }; done; shift 2; sleep 10; date +%s > "$0"; exec "$@"' $f.start $R $R/$L/work env VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 VJ_HY41_LOAD="${VJ_HY41_LOAD:-fast}" python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py "$@" > $f 2>&1; rc=$?; e=$(date +%s); b0=$(cat $f.start 2>/dev/null)
  { [ $rc != 0 ] && grep -q 'not drained' $f && ! grep -qE 'MEASURED|peak memory' $f; } || break; sleep 15; done
printf '%s\t%s\t%s\tcards=%s\trc=%s\t%s\t%s\t%s\tsec=%s\n' "$(date '+%m-%d %H:%M:%S')" $L $n $c $rc "$(git -C $R/$L/src rev-parse --short HEAD)" "$(grep -h 'peak memory' $f | tail -1)" "$f" "$([ -s $f.start ] && echo $((e-$(cat $f.start))) || echo 0)" >> $R/CARD-LOG.tsv; rm -f $f.start
# Crash guard (2026-12-25 01:02: a page fault on two cards led to resets of both and froze the PC): a lane whose run faults loses the cards, a card reset closes them for all
if [ $rc != 0 ] && [ -n "$b0" ]; then k=$(journalctl -k --no-pager -o cat --since "@$b0" 2>/dev/null | grep -E 'amdgpu.*(page fault|GPU reset begin|preemption failed)'); if [ -n "$k" ] || grep -q 'completion failed GPU' $f; then
  echo "$(date '+%m-%d %H:%M:%S') run $n: page fault or hang on a card. Find the launch and the wrong address on the CPU, add the check of all launch addresses against the card's allocations, report in NOTES.md; the coordinator opens the cards again." > $R/$L/work/NO-CARDS; echo "CRASH GUARD: $(cat $R/$L/work/NO-CARDS)"
  echo "$k" | grep -qE 'GPU reset begin|preemption failed' && echo "$(date '+%m-%d %H:%M:%S') closed for all lanes: card reset during $L/$n" > $R/CARDS_DOWN; fi; fi
[ -n "$b0" ] && awk -F'\t' -v a=$b0 -v e=$e '$1>=a-12&&$1<=e+12' $R/hwlog.tsv 2>/dev/null | python3 -I -B $R/hwsum.py >> $f    # clocks, power cap, TMem before, during and after
tail -n ${TAIL:-60} $f | cut -c1-400; echo "rc=$rc log=$f"; tail -n 8 $R/$L/work/INBOX.md; exit $rc
