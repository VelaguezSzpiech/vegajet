#!/bin/bash
# submit.sh LANE NAME SCRIPT ARGS...: submits a prepared run of a stopped lead; repeats while card.sh refuses for the queue limit, priority or free RAM. VJ_DESC, PLACE from the environment.
# Coordinator only: before/after runs prepared before the proof rule of 2026-12-25 (their chains are already in the queue)
[ -n "$VJ_PROOF$VJ_KIND" ] || export VJ_KIND="exact: coordinator run prepared before the proof rule, compares switches in one load"
R=/srv/dev/projects/ds41-iq1m; L=$1 N=$2; shift 2; cd $R/$L/work; export VJ_LANE=$L
for i in $(seq 60); do o=$(bash "$@" 2>&1); echo "$(date +%H:%M) $o" | tail -40; echo "$o" | grep -qE 'REFUSED: (lane|the combined)|GiB of RAM free' || exit 0; sleep 120; done
