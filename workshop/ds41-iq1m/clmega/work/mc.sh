#!/bin/bash
# mc.sh MODDIR [REPS] [PROGRAM]: --dry of the engine program with the mega14 arms, only its kernel file messages
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
m1=0x1f597ffe,0x5f597ffe,0xdf597ffe; m6=0x5f5b5ffe,0x5f5b5ffe,0x5f5b5ffe
nice -n19 taskset -c 0-8,12-20 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=3 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_SWEEP_OPTS=$m1 VJ_IQ_SWEEP_OPTS_M1=$m1 VJ_IQ_SWEEP_OPTS_M6=$m6 \
 VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_REPS=${2:-41} VJ_IQ_PAUSE_SEC=45 ${3:-$W/b/mc1/iq} --no-fallback --dry ${G[0]} $P/iq1s/work/place/S302.place $1 $P/main/work/t26/in26/fit-code.in 1200 2>&1 | grep -v "^DERIVED rank" | cut -c1-230; echo "rc=${PIPESTATUS[0]}"
