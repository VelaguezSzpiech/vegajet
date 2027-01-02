#!/bin/bash
# usage: run.sh BUILD NAME POS [ENV=..]...   whole step on the three cards; with VJ_IQ_LAYER_DUMP=1 it ends with the parity check
P=/srv/dev/projects/ds41-iq1m; B=$1 N=$2 POS=$3; shift 3
# The queue drops waiting jobs on a short heartbeat stall or undrained VRAM: the program never started, so queue again.
NF=; grep -qa -- --no-fallback $P/main/work/step/$B/iq && NF=--no-fallback # builds before UPDATE 68 do not know it
for try in 1 2 3 4; do
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
VJ_DESC="${VJ_DESC:-Measures the speed of the whole model at $POS tokens of context and checks that results stay exact; one side of a before/after comparison (build $B)}" VJ_LANE=main $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 "$@" $P/main/work/step/$B/iq $NF --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ${PLACE:-$P/iq1s/work/place/S302.place} $P/main/work/step/$B/mod $P/main/work/t26/in26/fit-code.in $POS 2>&1 | tail -1
grep -qa 'MEASURED\|vegajet::kfd' $P/main/work/cards/$N.log && break
tail -1 $P/main/work/cards/$N.log | grep -q 'heartbeat\|not drained' || break
sleep 20
done
grep -aE 'med_step|SPREAD|G2 parity|EXACT|FAIL|NO-FALLBACK|refused|chain' $P/main/work/cards/$N.log | cut -c1-215
case " $* " in *LAYER_DUMP*) python3 -I $P/gate/parity.py $P/main/work/cards/$N.log $POS | tail -24;; esac
