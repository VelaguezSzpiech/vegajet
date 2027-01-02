#!/bin/bash
# ced2: speed of the shortcut and of clpipe's three switches (31), five alternating rounds, 1,200 tokens, cooling pauses
cd "$(dirname "$0")"; . ./env.sh
VJ_LANE=clprefill ../../card.sh -p iq-tile-ced -c 0,1,2 -t 300 -d "Measures the speed of reading a 1200-token prompt when the second half of the model reads only the end of it" ced2 -- env VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS='fa:0,31fa:0,fa:128,31fa:128' VJ_IQ_REPS=5 VJ_IQ_PAUSE_SEC=6 "$PWD/pre39/iq_tile_prefill" "$G" "$P" "$PWD/pre39/mod" "$PWD/ced/in/code-py.in" 1280 1200 > ced2.out 2>&1; echo "ced2 rc=$?"; grep -E "MEASURED|FAIL" cards/ced2.log | cut -c1-330
