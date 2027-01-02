#!/bin/sh
# gq3.sh PURPOSE MAXSEC cmd...: GPU job of the Qwen4 lanes (CARDS=0,1,2 by default, or CARDS=0 etc.), one at a time across all
# lanes. Agreed with the DeepSeek and Nano sessions on 2026-12-22: queue behind a running job, but not while a job of another
# session is already waiting (at most 10 minutes), so that everyone gets turns. While /srv/dev/projects/qwen4-race/GPU_PAUSE exists nothing is queued.
# Retries only when no grant was given.
R=/srv/dev/projects/qwen4-race; B=/srv/dev-bulk/builds/m5n
exec 8> $R/.gq.lock; flock 8
[ -e $R/GPU_PAUSE ] && { echo "GPU_PAUSE: $(cat $R/GPU_PAUSE)" >&2; exit 75; }
t=0
while [ $t -lt 600 ] && gpuq status 2>/dev/null | python3 -c 'import json,sys; sys.exit(0 if any(x["state"]=="waiting" for x in json.load(sys.stdin)["jobs"]) else 1)'; do
  sleep 2; t=$((t+2))
  [ -e $R/GPU_PAUSE ] && { echo "GPU_PAUSE: $(cat $R/GPU_PAUSE)" >&2; exit 75; }
done
exec 9> $B/.gq3.lock; flock 9
p=$1; m=$2; shift 2; e=$B/.gq3_q4-$p.err
for i in 1 2 3; do
  [ -e $R/GPU_PAUSE ] && { echo "GPU_PAUSE: $(cat $R/GPU_PAUSE)" >&2; exit 75; }
  gpuq run --cards ${CARDS:-0,1,2} --wait 1500 --max-sec $m --stop-on-disconnect --purpose $p -- "$@" 2> $e 8>&- 9>&-; rc=$?
  if [ $rc -ne 0 ] && grep -qE 'not drained|no grant' $e; then sleep 20; continue; fi
  break
done
tail -2 $e >&2; exit $rc
