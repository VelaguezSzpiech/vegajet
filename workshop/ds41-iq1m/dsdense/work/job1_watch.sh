#!/bin/bash
P=/srv/dev/projects/ds41-iq1m; L=$P/main/work/cards/cap315d240c.log; pid=$(cat $P/dsdense/work/job1.pid)
while kill -0 $pid 2>/dev/null; do
  if grep -qa 'MEASURED\|vegajet::kfd' $L 2>/dev/null; then break; fi
  sleep 10
done
sleep 2
{
echo "date=$(date)"
echo "pid_alive=$(kill -0 $pid 2>/dev/null && echo yes || echo no)"
echo "gpuq_rc=$(ps -o pid= -p $pid | wc -l)"
grep -aE 'DERIVED|MEASURED RAM startup|EXACT m=|SPREAD m=|G2 verify|G2 parity|PATH m=|FAIL|NO-FALLBACK|refused' $L | cut -c1-240
} > $P/dsdense/work/job1_done.txt 2>&1
