#!/bin/bash
set -e
cd /srv/dev/projects/ds41-iq1m/astra/work
./m6verify86-probe --tp3 pre86/mod pre86/mod pre86/mod pre86/mod
VJ_IQ_VERIFY_FLOW=1 \
VJ_IQ_SWEEP_ARMS='VJ_IQ_GPU_TAPS=0,VJ_IQ_PUB_DEFER=0;VJ_IQ_GPU_TAPS=1,VJ_IQ_PUB_DEFER=0;VJ_IQ_GPU_TAPS=1,VJ_IQ_PUB_DEFER=1' \
VJ_IQ_SWEEP_M=6 VJ_IQ_SWEEP_REPS=5 \
./pre86/iq_prefill_decode --no-fallback --verify-sweep "$1" "$2" "$3" "$4" "$5"
