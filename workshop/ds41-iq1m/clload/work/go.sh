#!/bin/bash
# go.sh BUILD NAME POS "ARMS" [ENV=..]...
P=/srv/dev/projects/ds41-iq1m; W=$P/clload/work; B=$1 N=$2 POS=$3 A=$4; shift 4
until [ $(awk '/MemAvailable/{print int($2/104857.6)}' /proc/meminfo) -ge 405 ]; do sleep .5; done
VJ_LANE=clload VJ_DESC="$VJ_DESC" TAIL=1 $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 "$@" $W/arms.py $W/b/$B/iq $W/b/$B/mod /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S302.place $P/main/work/t26/in26/fit-code.in $POS $A
grep -aE '^ARM|MEASURED (load|phase|RAM)|SPREAD|EXACT|FAIL|refused|comparison' $W/cards/$N.log | cut -c1-200
