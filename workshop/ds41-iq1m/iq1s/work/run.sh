# run.sh NAME MAXSEC PROGRAM ARGS...   (three cards, heat guard, one retry loop only while the last job drains)
cd /srv/dev/projects/ds41-iq1m/iq1s/work; n=$1; m=$2; shift 2
for k in 1 2 3 4; do
timeout $((m+80)) gpuq run --cards 0,1,2 --wait 30 --max-sec $m --purpose iq1s-$n -- env VJ_ALLOW_GPU=1 $EXTRA VJ_IQ_MRI=${MRI:-0} python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py "$@" > $n.log 2>&1; rc=$?
{ [ $rc != 0 ] && grep -qE 'not drained|"waiting"' $n.log && ! grep -q MEASURED $n.log; } || break; sleep 20; done; echo "$n rc=$rc try=$k"; exit $rc
