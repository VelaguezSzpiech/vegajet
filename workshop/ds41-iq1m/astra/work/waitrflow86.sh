#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/astra/work
while true; do
  if [ -e cards/rflow86ab.log ]; then exit 0; fi
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -ge 40 ]; then
    VJ_LANE=astra /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 300 -d "Checks whether passing the draft inputs, published state and window commit on the cards shortens a six-row step with identical tokens" rflow86ab -- ./cardjob86.sh /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf /srv/dev/projects/ds41-iq1m/iq1s/work/place/S302.place /srv/dev/projects/ds41-iq1m/astra/work/pre86/mod /srv/dev/projects/ds41-iq1m/main/work/t26/in26/fit-code.in 16 > cardrun86.out 2>&1
    rc=$?
    echo "$rc" > cardrun86.rc
    if [ $rc -eq 0 ]; then exit 0; fi
    if grep -q "combined run of clmega/clint" cardrun86.out || grep -q "only .* GiB of RAM free" cardrun86.out; then sleep 30; continue; fi
    exit $rc
  fi
  sleep 5
done
