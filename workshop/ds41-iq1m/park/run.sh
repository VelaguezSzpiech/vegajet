#!/bin/bash
# run.sh papers|novel|short --cpu | NAME : the parked fastest version (tag parked-20261226, build merge4f): plain and drafted real prose. --cpu = checks only, nothing on the cards.
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; export BUILD=/srv/dev-bulk/builds/ds41-iq1m-clctx/merge4f; F=/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far; K=${1:?papers, novel or short}; N=${2:---cpu}
case $K in papers) t=1m; export FAR=$F/p1m;; novel) t=1m; export FAR=$F/pn1m;; short) t=short;; *) echo "papers, novel or short"; exit 2;; esac
[ "$N" != --cpu ] || exec bash $P/clprefill/work/score.sh $t stack --cpu
exec bash $P/clprefill/work/score.sh $t stack "$N" -m "trace: speed level of the parked version on real prose, no gain is claimed"
