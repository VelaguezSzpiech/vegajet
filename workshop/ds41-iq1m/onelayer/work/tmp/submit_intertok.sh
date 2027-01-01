#!/bin/bash
# wait until the 3-runs/hour window from 05:07:13 drops (06:07:20) then submit intertok card run; retry on gate refusal
cd /srv/dev/projects/ds41-iq1m/onelayer/work
target=$(date -d "today 06:07:25" +%s)
while [ "$(date +%s)" -lt "$target" ]; do sleep 10; done
for i in $(seq 1 60); do
  if [ -e cards/intertok_both1.log ]; then echo "already has log"; break; fi
  echo "attempt $i $(date +%H:%M:%S) avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
  bash intertok.sh intertok_both1 16,1200 > tmp/intertok_both1.try 2>&1
  rc=$?
  echo "rc=$rc"; tail -n 8 tmp/intertok_both1.try
  [ -e cards/intertok_both1.log ] && { echo "RUN LOGGED"; break; }
  sleep 30
done
