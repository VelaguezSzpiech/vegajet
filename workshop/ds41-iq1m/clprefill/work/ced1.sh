#!/bin/bash
# ced1: quality of the shortcut. Seven texts of 1,200 tokens + 64 forced ones and a needle of 4,032; the exact arms (whole prompt as replay, switches of clpipe) on the first text only
cd "$(dirname "$0")"; . ./env.sh; I=$PWD/ced/in
IN=$I/story-en.in,$PWD/in/needle4k-50.in,$I/story-de.in,$I/code-py.in,$I/code-cpp.in,$I/man-de.in,$I/errors-en.in,$I/code-py2.in # least important last
VJ_LANE=clprefill ../../card.sh -p iq-tile-ced -c 0,1,2 -t 300 -d "Checks how much the answers change when the second half of the model reads only the end of a prompt, on eight texts" ced1 -- env VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS='fa:0,fa:128,fa:256,fa:384,fa:p!,31fa:0!,31fa:128!' VJ_IQ_REPS=0 VJ_IQ_PAUSE_SEC=2 "$PWD/pre39/iq_tile_prefill" "$G" "$P" "$PWD/pre39/mod" "$IN" 1280 0 > ced1.out 2>&1; echo "ced1 rc=$?"; grep -E "MEASURED|FAIL" cards/ced1.log | cut -c1-330
