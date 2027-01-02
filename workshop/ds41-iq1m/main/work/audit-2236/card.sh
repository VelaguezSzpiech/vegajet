#!/bin/bash
# card.sh [-c CARDS] [-t SEC] NAME -- COMMAND...   Card run for a lane: queue, heat guard, log, shared list of results.
# -c physical cards: default 1; 2 or 0 also fine for one-card work; 0,1,2 for TP3 probes and the real model. -t: default 120, at most 300.
# Log: LANE/work/cards/NAME.log. One line per run goes to CARD-LOG.tsv, which every lane reads.
R=/srv/dev/projects/ds41-iq1m; c=1; t=120; while getopts c:t: o; do case $o in c) c=$OPTARG;; t) t=$OPTARG;; *) exit 2;; esac; done; shift $((OPTIND-1))
n=$1; [ "$2" = -- ] || { sed -n 2,4p $0; exit 2; }; shift 2; L=${VJ_LANE:-$(pwd | sed -nE "s#^$R/([a-z0-9]+)/.*#\1#p")}
[[ $L =~ ^[a-z0-9]+$ && $n =~ ^[A-Za-z0-9_.-]+$ && $c =~ ^[012](,[012])*$ && $t =~ ^[0-9]+$ ]] && [ $# -gt 0 ] && [ $t -le 300 ] || { echo "bad lane, name, cards, time or no command"; exit 2; }
d=$R/$L/work/cards; mkdir -p $d; f=$d/$n.log; [ -e $f ] && { echo "$f exists: use a new name per run"; exit 2; }
if echo "$*" | grep -q '\.gguf'; then [ $c = 0,1,2 ] || { echo "the real model needs -c 0,1,2"; exit 2; }; a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ $a -ge 40 ] || { echo "only $a GiB of RAM free, the real model needs 40: try later"; exit 3; }; fi
[ -z "$GPUQ_CARDS" ] || { echo "do not nest"; exit 2; }
for b in $R/main/work/overnight/CARDS_DOWN $R/$L/work/NO-CARDS; do [ -e $b ] && { cat $b; exit 4; }; done
# The full-model runs are the bottleneck (2026-12-24): lanes may have one waiting three-card run, leads two. Bundle arms into one run instead.
if [ $c = 0,1,2 ]; then m=1; case $L in cl*) m=2;; main|noram) m=9;; esac; q=$(gpuq status 2>/dev/null | python3 -I -c "
import json,sys
try: print(sum(j.get('state')=='waiting' and len(j.get('cards',[]))==3 and j.get('purpose','').startswith('lane-$L-') for j in json.load(sys.stdin)['jobs']))
except Exception: print(0)"); [ "${q:-0}" -lt $m ] || { echo "REFUSED: lane $L already has $q three-card run(s) waiting (limit $m). Put all arms into ONE run (VJ_IQ_ARMS or alternating switches in one process), or work on the CPU / one card until it has run."; exit 5; }; fi
# Agreed with the Hy4.1 session (2026-12-24): at most two waiting jobs of any size per lane.
case $L in main|noram) ;; *) q=$(gpuq status 2>/dev/null | python3 -I -c "
import json,sys
try: print(sum(j.get('state')=='waiting' and j.get('purpose','').startswith('lane-$L-') for j in json.load(sys.stdin)['jobs']))
except Exception: print(0)"); [ "${q:-0}" -lt 2 ] || { echo "REFUSED: lane $L already has $q jobs waiting (limit 2). Pack variants into one job."; exit 5; };; esac
for k in 1 2 3 4; do gpuq run --cards $c --wait 3600 --max-sec $t --stop-on-disconnect --purpose lane-$L-$n -- env VJ_ALLOW_GPU=1 python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py "$@" > $f 2>&1; rc=$?
  { [ $rc != 0 ] && grep -q 'not drained' $f && ! grep -qE 'MEASURED|peak memory' $f; } || break; sleep 15; done
printf '%s\t%s\t%s\tcards=%s\trc=%s\t%s\t%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $L $n $c $rc "$(git -C $R/$L/src rev-parse --short HEAD)" "$(grep -h 'peak memory' $f | tail -1)" "$f" >> $R/CARD-LOG.tsv
tail -n ${TAIL:-60} $f | cut -c1-400; echo "rc=$rc log=$f"; bash $R/news.sh $L; exit $rc
