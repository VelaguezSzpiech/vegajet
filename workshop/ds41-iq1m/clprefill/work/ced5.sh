#!/bin/bash
# ced3.sh a|b|speed : ced1 without the finished first text, longer pauses, needle on cool cards (ced1 hit the heat stop); speed = ced2 with longer pauses, clpipe's switches only with the shortcut
cd "$(dirname "$0")"; . ./env.sh; I=$PWD/ced/in; T=$PWD/pre39/iq_tile_prefill
case $1 in
 a) IN=$PWD/in/needle4k-50.in,$I/story-de.in,$I/code-py.in,$I/code-cpp.in; A='fa:0,fa:128,fa:384'; R=0; Z=10; Q=0; D="Checks how much the answers change when the second half of the model reads only the end of a prompt, texts 2 to 5 of 8";;
 b) IN=$I/man-de.in,$I/errors-en.in,$I/code-py2.in; A='fa:0,fa:128,fa:384'; R=0; Z=6; Q=0; D="Checks how much the answers change when the second half of the model reads only the end of a prompt, texts 6 to 8 of 8";;
 speed) IN=$I/code-cpp.in; A='fa:0,fa:128,31fa:128'; R=5; Z=8; Q=1200; D="Measures the speed of reading a 1200-token prompt when the second half of the model reads only the end of it";;
 *) exit 2;;
esac
if [[ $2 == dry ]]; then DRY=1 VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_REPS=$R VJ_IQ_PAUSE_SEC=$Z "$T" "$G" "$P" "$PWD/pre39/mod" "$IN" 1280 $Q 2>&1 | grep -v manifest | tail -2 | cut -c1-200; exit ${PIPESTATUS[0]}; fi
VJ_LANE=clprefill ../../card.sh -p iq-tile-ced -c 0,1,2 -t 300 -d "$D" ced5$1 -- env VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_REPS=$R VJ_IQ_PAUSE_SEC=$Z "$T" "$G" "$P" "$PWD/pre39/mod" "$IN" 1280 $Q > ced5$1.out 2>&1; r=$?; echo "ced5$1 rc=$r"; grep -aE "MEASURED (CED|ced|tile)|FAIL|STOPPED" cards/ced5$1.log | cut -c1-330; exit $r
