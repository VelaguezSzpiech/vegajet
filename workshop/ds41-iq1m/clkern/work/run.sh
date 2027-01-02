#!/bin/bash
# run.sh BUILD NAME POS [ENV=..]...   whole step, three cards, 31.5 GiB placement
P=/srv/dev/projects/ds41-iq1m; B=$1 N=$2 POS=$3; shift 3; case $B in /*) ;; *) B=$P/clkern/work/step/$B;; esac
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
VJ_LANE=clkern $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_CARD_LIMIT_GIB=31.5 "$@" $B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S315.place $B/mod $P/main/work/t26/in26/fit-code.in $POS >/dev/null 2>&1
grep -aE 'SPREAD|med_step|EXACT|FAIL|NO-FALLBACK|refused|rror' $P/clkern/work/cards/$N.log | cut -c1-260; tail -1 $P/clkern/work/cards/$N.log | cut -c1-200
