#!/bin/bash
# ab.sh BUILD POS KERNELLOG GGUF: both layouts in one card job: off, on (the layout is fixed at load, so one process each)
P=/srv/dev/projects/ds41-iq1m; B=$P/clunlock/work/step/$1; G=$4 # the model path stays on the command line: card.sh checks the free RAM when it sees it
# No model run without a passed kernel test: take the log, or run the test here on the first card.
grep -qa '^ALL PASS' $3 || { W=$P/clunlock/work/lut; timeout 90 $W/eng $W/experts_l7.bin $W/eng_a.hsaco $W/eng_b.hsaco | tee $P/clunlock/work/cards/eng-inline.txt; grep -q '^ALL PASS' $P/clunlock/work/cards/eng-inline.txt || { echo "kernel test has not passed: stop"; exit 9; }; }
free(){ awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo; }
[ $(free) -ge 40 ] || { echo "only $(free) GiB of RAM free at start: stop"; exit 3; }
drained(){ for f in /sys/class/drm/card[0-9]*/device/mem_info_vram_used; do [ "$(cat $f)" -lt 1073741824 ] || return 1; done; }
for pl in ${ARMS:-0 1}; do for i in $(seq 30); do drained && break; sleep 1; done; drained || { echo "VRAM not drained: stop"; exit 7; }
 echo "== ARM planar=$pl start $(date +%T)"
 [ $2 -gt 448 ] && export VJ_IQ_PAUSE_SEC=45
 VJ_IQ_EXACT=1 VJ_IQ_PLANAR=$pl VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SWEEP_REPS=${REPS:-41} VJ_IQ_CARD_LIMIT_GIB=31.5 $B/iq --no-fallback --verify-sweep $G $P/iq1s/work/place/S315.place $B/mod $P/main/work/t26/in26/fit-code.in $2; echo "== ARM planar=$pl rc=$? end $(date +%T)"; done
