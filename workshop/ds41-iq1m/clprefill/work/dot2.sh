#!/bin/bash
# dot2: one card, gate and up of the routed experts (Q1_0, IQ1_S), three real wave sizes, plus the shared expert's jobs: float against pack + 8-bit, real weights
[[ $1 == go ]] || { echo "dot2.sh go : submits a card run (coordinator only)"; exit 2; }
cd "$(dirname "$0")"
VJ_LANE=clprefill ../../card.sh -m "screen: iq-tile-dot-gate speed and values of the approved approximate expert products of the prompt against the float kernels on one card" -c 0 -t 120 -d "Compares the float and the new 8-bit expert products for reading prompts on one card, for speed and for correct values" dot2 -- env VJ_CODE_VRAM=1 ROUNDS=11 bash -c '"$0/q8mix/probe2" "$0/pre41/mod" "$0/pre41/mod" && "$0/q8mix/jobs" "$0/pre41/mod" "$0/pre41/mod"' "$PWD" > dot2.out 2>&1; echo "dot2 rc=$?"; grep -E "RESULT|q8mix|q8jobs|FAIL" cards/dot2.log | cut -c1-330
