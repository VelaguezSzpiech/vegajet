#!/bin/bash
# stage1.sh ROUTE... | dry : first card run of overnight/staging-prompt: the prompt default of the engine (whole bundle up to 4,096 tokens). One load.
# One text (needle4k-10 + story-en) read up to 1,200, 4,096 and 4,097 tokens, then 64 following one-row steps. Arms: 0 normal math, no shortcut | 1 the bundle named switch by
# switch, 380fa:384:1fe (measured before at 980 tok/s) | 2 the default of the engine | 3 the bundle without the three exact switches 8000, 10000, 20000 (fa:384:1fe)
# READ LIKE THIS, fixed on 2026-12-26 before the run (python3 stage1_read.py cards/stage1b.log):
#   PASS needs all: at 1,200 and 4,096 tokens arm 2 ran as 380fa:384:1fe and is bit-equal to arm 1; at 4,097 arm 2 ran as 0:0 without 8-bit and is bit-equal to arm 0;
#   arm 3 is bit-equal to arm 1 at all three lengths (the exact switches stay exact on several tiles); all lengths complete; no fault.
#   Speed: only written down, no claim. The quality of the bundle against normal math is printed by the tool for this one text: information, not the check the user wants before main.
cd "$(dirname "$0")"; . ./env.sh; M=${BUILD:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/m2}; IN=$PWD/in/needle4k-10.in+$PWD/ced/in/story-en.in
(cd $M/mods && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 2
g=$("$M/gate" "$M/mods/"*.hsaco 2>&1) || { grep -E "FATAL|gate FAIL" <<<"$g" | head -5; echo "MODULE GATE: refused"; exit 2; }; echo "MODULE GATE: $(grep -c 'hsaco gate PASS' <<<"$g") files pass, 0 fail"
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=0:0,380fa:384:1fe,auto,fa:384:1fe VJ_IQ_REPS=${REPS:-2} VJ_IQ_COOL=47,50 VJ_IQ_UNTIL_SEC=275,168)
[[ " ${*:2} " == *" dry "* ]] && { echo "dry is no route"; exit 2; }
if [[ $1 == dry ]]; then env DRY=1 "${E[@]}" "$M/iq_tile_prefill" "$G" "$P" "$M/mods" "$IN" 1280 1200,4096,4097 2>&1 | grep -v manifest | tail -4 | cut -c1-400; exit ${PIPESTATUS[0]}; fi
[[ -n $1 ]] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Checks that the new test version reads prompts up to 4096 words the fast way and longer ones with the normal math" stage1b -- env "${E[@]}" "$M/iq_tile_prefill" "$G" "$P" "$M/mods" "$IN" 1280 1200,4096,4097 > stage1b.out 2>&1; r=$?; echo "stage1b rc=$r"; [ -f cards/stage1b.log ] && python3 stage1_read.py cards/stage1b.log; exit $r
