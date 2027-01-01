#!/bin/bash
# planar_ab.sh BUILD GGUF REPS  inside one card job: file layout, then sum tables (layout is fixed at load), arms ALL and none
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; B=$W/b/$1; ALL=$(python3 $W/arms2.py | cut -d, -f1)
for pl in 0 1; do
 for i in $(seq 40); do [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 40 ] && break; sleep 1; done
 echo "== LAYOUT planar=$pl start $(date +%T)"
 VJ_IQ_PLANAR=$pl VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 VJ_IQ_SWEEP_OPTS=$ALL,none VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=$3 VJ_IQ_SWEEP_WARM=1 VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_EXACT=1 $B/iq --no-fallback --verify-sweep $2 $P/iq1s/work/place/S302.place $B/mod $P/main/work/t26/in26/fit-code.in 16
 echo "== LAYOUT planar=$pl rc=$? end $(date +%T)"
done
