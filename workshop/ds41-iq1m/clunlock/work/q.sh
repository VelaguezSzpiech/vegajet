#!/bin/bash
# q.sh BUILD POS ARM NAME "DESCRIPTION": one arm, one card job (loading takes 180 s, two do not fit in 300 s). DESCRIPTION: a new sentence per run (UPDATE 86)
cd /srv/dev/projects/ds41-iq1m/clunlock/work
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 3; done
VJ_LANE=clunlock TAIL=3 ../../card.sh -c 0,1,2 -t 300 -d "$5" $4 -- env ARMS=$3 $PWD/ab.sh $1 $2 $PWD/cards/eng-inline.txt /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf | cut -c1-300
grep -a "SPREAD\|EXACT\|parity(\|FAIL\|stop\|peak\|comparison" cards/$4.log | cut -c1-240
