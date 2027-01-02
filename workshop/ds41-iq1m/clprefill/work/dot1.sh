#!/bin/bash
# dot1: one card, five shapes of the Q5_K prompt product, today against pack + 8-bit, 11 alternating rounds, real weights
cd "$(dirname "$0")"
VJ_LANE=clprefill ../../card.sh -m "screen: iq-tile-dot-q5k speed and values of the approved approximate prompt product against the float kernel on one card" -c 0 -t 120 -d "Compares the float and the new 8-bit matrix product for reading prompts on one card, for speed and for correct values" dot1 -- env VJ_CODE_VRAM=1 ROUNDS=11 "$PWD/q8dot/probe2" "$PWD/pre39/mod" "$PWD/q8dot/c" > dot1.out 2>&1; echo "dot1 rc=$?"; grep -E "RESULT|q8dot|FAIL" cards/dot1.log | cut -c1-330
