#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/onelayer/work
export VJ_DESC="Decides whether folding the 40-layer ring commit into the LM-head batch removes the 0.59-0.76 ms inter-token pause over 32 consecutive exact one-row tokens at positions 16 and 1200"
for i in $(seq 1 60); do
  [ -e cards/intertok_both1.log ] && { echo "log exists"; break; }
  echo "attempt $i $(date +%H:%M:%S) avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
  bash intertok.sh intertok_both1 16,1200 > tmp/intertok_both1.try 2>&1
  rc=$?
  echo "rc=$rc"; tail -n 15 tmp/intertok_both1.try
  [ -e cards/intertok_both1.log ] && { echo "RUN LOGGED"; tail -n 40 cards/intertok_both1.log; break; }
  sleep 20
done
