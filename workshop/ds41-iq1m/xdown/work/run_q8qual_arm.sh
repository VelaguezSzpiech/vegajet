#!/bin/bash
# usage: run_q8qual_arm.sh NAME Q8VAL MODDIR
P=/srv/dev/projects/ds41-iq1m; X=$P/xdown/work; N=$1; Q=$2; MID=$3
until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 40 ]; do sleep 10; done
VJ_LANE=xdown $P/card.sh -c 0,1,2 -t 300 "$N" -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ1S_Q8_DOT4=$Q $X/q8_quality /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S302.place $X/eng/$MID $P/main/work/t26/in26/test-code.in 1000
