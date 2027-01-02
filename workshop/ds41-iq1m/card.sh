#!/bin/bash
# card.sh -d "WHAT AND WHY" [-c CARDS] [-t SEC] NAME -- COMMAND...   Card run for a lane: queue, heat guard, log, shared list of results.
# -c physical cards: default any (the card with the shortest queue); 0, 1 or 2 only when a test needs that card (card 1 has the slow x8 link; before/after pairs go into one job or on one fixed card); 0,1,2 for TP3 probes and the real model. -t: default 120, at most 300.
# -p SLUG[,SLUG] (or VJ_PROOF): speed test, needs a committed Iron Rule proof that passes (card_gate.py). -m "trace|exact|load|fix: reason" (or VJ_KIND): run without a speed claim.
# card.sh explain NAME "cause": after a failed run, before the lane may queue the next one.
# -d (or VJ_DESC): required by the owner: one plain sentence, 20-256 characters, what this run tests and why, no lane or kernel names, no secrets.
# Log: LANE/work/cards/NAME.log. One line per run goes to CARD-LOG.tsv, which every lane reads.
R=/srv/dev/projects/ds41-iq1m; c=any; t=120; D=${VJ_DESC:-}; while getopts c:t:d:p:m: o; do case $o in p) export VJ_PROOF=$OPTARG;; m) export VJ_KIND=$OPTARG;; d) D=$OPTARG;; c) c=$OPTARG;; t) t=$OPTARG;; *) exit 2;; esac; done; shift $((OPTIND-1))
if [ "$1" = explain ]; then L=${VJ_LANE:-$(pwd | sed -nE "s#^$R/([a-z0-9]+)/.*#\1#p")}; [[ $L =~ ^[a-z0-9]+$ ]] && [ -d $R/$L/work ] && grep -q $'\t'"$L"$'\t'"$2"$'\t' $R/CARD-LOG.tsv && [ ${#3} -ge 30 ] || { echo 'use: VJ_LANE=lane card.sh explain NAME "cause and what was changed" (30 characters or more, NAME from CARD-LOG.tsv)'; exit 2; }; printf '%s\t%s\t%s\n' "$2" "$(date '+%m-%d %H:%M')" "${3//[$'\t\n']/ }" >> $R/$L/work/EXPLAINED.tsv; echo noted; exit 0; fi
n=$1; [ "$2" = -- ] || { sed -n 2,7p $0; exit 2; }; shift 2; L=${VJ_LANE:-$(pwd | sed -nE "s#^$R/([a-z0-9]+)/.*#\1#p")}
[[ $L =~ ^[a-z0-9]+$ && $n =~ ^[A-Za-z0-9_.-]+$ && $c =~ ^(any|[012](,[012])*)$ && $t =~ ^[0-9]+$ ]] && [ $# -gt 0 ] && [ $t -le 300 ] || { echo "bad lane, name, cards, time or no command"; exit 2; }
{ [ $L = noram ] && [ -z "$D" ]; } || { [ ${#D} -ge 20 ] && [ ${#D} -le 256 ]; } || { echo "REFUSED: add -d \"what this run tests and why\" (or VJ_DESC): one plain sentence, 20 to 256 characters, understandable without lane or kernel names. Read the waiting descriptions in gpuq status first, so that no test is run twice."; exit 2; }
d=$R/$L/work/cards; mkdir -p $d; f=$d/$n.log; [ -e $f ] && { echo "$f exists: use a new name per run"; exit 2; }
if echo "$*" | grep -q '\.gguf'; then [ $c = 0,1,2 ] || { echo "the real model needs -c 0,1,2"; exit 2; }; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $a -ge 40 ] || { echo "only $a GiB of RAM free, the real model needs 40: try later"; exit 3; }; fi
[ -z "$GPUQ_CARDS" ] || { echo "do not nest"; exit 2; }
for b in $R/main/work/overnight/CARDS_DOWN $R/$L/work/NO-CARDS; do [ -e $b ] && { cat $b; exit 4; }; done
# Checks shared by all engines (2026-12-28): 6 = repair the command, 75 = the queue is closed, not your fault. preflight.py adds what only this engine needs
python3 -B /srv/dev/projects/vegajet-ops/vj check ds41 -c $c --wait 180 -- "$@" || exit $?
python3 -I $R/preflight.py "$@" || exit 6 # missing program, folder or damaged kernel list: do not queue
python3 -B $R/fault_gate.py check $L "$@" || exit 8 # no second run of a program that caused a memory fault (crash of 2026-12-25)
VJ_CARDS=$c VJ_LANE=$L VJ_RUN=$n python3 $R/card_gate.py $L || exit 7 # Iron Rule first (owner, 2026-12-25)
# The deciding runs of the integration go first (audit 2026-12-24): while clmega or clint wait, the others add no three-card run. cldraft is exempt (repeatability).
if [ $c = 0,1,2 ]; then case $L in clmega|clint|cldraft|main|noram) ;; *) gpuq status 2>/dev/null | grep -qE '"purpose": "lane-(clmega|clint)-' && gpuq status | python3 -I -c "
import json,sys
sys.exit(not any(j['state']=='waiting' and j['purpose'].startswith(('lane-clmega-','lane-clint-')) for j in json.load(sys.stdin)['jobs']))" && { echo "REFUSED: the combined run of clmega/clint is waiting and goes first. Give your arm to clmega or go on with the CPU."; exit 5; };; esac; fi
# The full-model runs are the bottleneck (2026-12-24): lanes may have one waiting three-card run, leads two. Bundle arms into one run instead.
if [ $c = 0,1,2 ]; then m=1; case $L in cl*) m=2;; main|noram) m=9;; esac; q=$(gpuq status 2>/dev/null | python3 -I -c "
import json,sys
try: print(sum(j.get('state')=='waiting' and len(j.get('cards',[]))==3 and j.get('purpose','').startswith('lane-$L-') for j in json.load(sys.stdin)['jobs']))
except Exception: print(0)"); [ "${q:-0}" -lt $m ] || { echo "REFUSED: lane $L already has $q three-card run(s) waiting (limit $m). Put all arms into ONE run (VJ_IQ_ARMS or alternating switches in one process), or work on the CPU / one card until it has run."; exit 5; }; fi
# Agreed with the Hy4.1 session (2026-12-24): at most two waiting jobs of any size per lane.
case $L in main|noram) ;; *) q=$(gpuq status 2>/dev/null | python3 -I -c "
import json,sys
try: print(sum(j.get('state')=='waiting' and j.get('purpose','').startswith('lane-$L-') for j in json.load(sys.stdin)['jobs']))
except Exception: print(0)"); w=1; case $L in clmega|clint|clprefill|cldraft|clload) w=2;; esac; [ "${q:-0}" -lt $w ] || { echo "REFUSED: lane $L already has $q job(s) waiting (limit $w, order of the owner: no tests without need). Pack variants into one job."; exit 5; };; esac
# Load once, many tests (order of the owner, 2026-12-25): a program that knows the shared loading waits as a batch job; tests with the same model, placement, limit and layout share one load.
# Off without main/work/holder/ENABLED. VJ_BATCH=0 for a run that measures loading itself. A test that cannot attach runs alone as before.
H=$R/main/work/holder; B=; if [ $c = 0,1,2 ] && [ -e $H/ENABLED ] && [ "${VJ_BATCH:-1}" = 1 ] && ! printf '%s\n' "$@" "VJ_IQ_LOAD_THREADS=$VJ_IQ_LOAD_THREADS" | grep -qx 'VJ_IQ_LOAD_THREADS=0'; then
  M= P= X= Y=${VJ_IQ_CARD_LIMIT_GIB:-30.2}; for x in "$@"; do case $x in VJ_IQ_CARD_LIMIT_GIB=*) Y=${x#*=};; VJ_IQ_PLANAR=*|VJ_IQ_PLANAR_Q1=*) export "$x";; *.gguf) M=$x;; *.place) P=$x;; *=*) ;; *) [ -z "$X" ] && [ -f "$x" ] && [ -x "$x" ] && grep -q 'HOLDER ATTACHED' "$x" && X=$x;; esac; done
  [ -n "$M" ] && [ -n "$P" ] && [ -n "$X" ] && { M=$(realpath "$M"); P=$(realpath "$P"); B=1; }; fi
G="$R/settle.sh python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py"
run(){ if [ -n "$B" ]; then VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 gpuq-batch --holder "$H/vj_holder --model $M --place $P --limit $Y" --guard "$G" --max-sec $t --wait 3600 --purpose lane-$L-$n --desc "${D:-$n}" -- "$@"
  else gpuq run --cards $c --wait 3600 --max-sec $t --stop-on-disconnect --purpose lane-$L-$n ${D:+--desc "$D"} -- env VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 $G "$@"; fi; }
for k in 1 2 3; do t0=$(date +%s); run "$@" > $f 2>&1; rc=$?; [ $rc = 0 ] || python3 -B $R/fault_gate.py record $L $n $t0 "$@" >> $f 2>&1
  # The queue was closed or a card not empty yet, and the program never started: that is no failed test, try again, at most twice and only once the queue is open (2026-12-28; 20 blind tries before)
  w=; [ $rc = 0 ] || grep -qE 'MEASURED|peak memory' $f || { grep -aqE 'gpuq: closed|not drained' $f && w=1; }; [ -n "$w" ] || break; [ -e $R/main/work/overnight/CARDS_DOWN ] && break; sleep ${VJ_RETRY_SEC:-60}; python3 -B /srv/dev/projects/vegajet-ops/vj check ds41 -c $c --wait 180 -- "$@" >> $f 2>&1 || break; done
if [ $rc = 0 ] && [ -n "$VJ_PROOF" ]; then python3 -B $R/gate/run_check.py $L $f "$VJ_PROOF" > $f.check 2>&1 || rc=90; cat $f.check >> $f; rm -f $f.check; fi # 90 = the change was not active
S=$rc; [ $rc = 0 ] || { { [ -n "$w" ] || grep -aq '^\(gpuq: \)\?CARD GUARD' $f; } && S=queue; } || { grep -aqE '^gpuq: (cancelled|queue timeout)' $f && ! grep -qE 'peak memory' $f && S=cancelled; }
[ $c != any ] || c=$(grep -aoE '"cards": \[[0-9]' $f | tail -1 | grep -oE '[0-9]$' || echo any) # the card that gpuq chose
printf '%s\t%s\t%s\tcards=%s\trc=%s\t%s\t%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $L $n $c $S "$(git -C $R/$L/src rev-parse --short HEAD)" "$(grep -h 'peak memory' $f | tail -1)" "$f" >> $R/CARD-LOG.tsv
tail -n ${TAIL:-60} $f | cut -c1-400; echo "rc=$rc log=$f"; bash $R/news.sh $L; exit $rc
