cd /srv/dev/projects/ds41-iq1m/main/work/t24; n=$1; m=$2; shift 2
exec timeout $((m+80)) gpuq run --cards 0,1,2 --wait 30 --max-sec $m --purpose iq1m-$n -- env VJ_ALLOW_GPU=1 $EXTRA VJ_IQ_MRI=${MRI:-0} python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py "$@" > $n.log 2>&1
