#!/bin/bash
# qual2.sh ROUTE... | dry : needle at 4,032 words and quality arms with a noise floor. One load, no speed rounds. Arm 0 = float, replay 384.
# DOT8 field: bits 0-7 8-bit shapes (1 o_a 4096, 2 o_b 3072, 4 q_b 1280, 8 o_b 2048, 10 shared gate/up, 20 shared down, 40 Q1_0, 80 IQ1_S experts),
# bits 8-13 the first six shapes in two planes, N0000 float with the last bit of one input per prompt token flipped (noise floor).
# story-en: all arms. needle4k: float, one nudge, ff, 1fe (4096 in two planes), 3fc0 (all Q5_K in two planes, experts 8-bit).
# READ LIKE THIS, fixed before the run. The limits of qual1.sh stay (mean KL 0.005, max 0.1, top-1 lost at margin 0.5, loss 0.02, needle found):
#   floor = largest mean KL of the three nudges on story-en. An arm is "in the noise" if its mean KL is at most twice the floor. The floor explains, it raises no limit.
#   A shape is "bad" if alone it has a mean KL above 0.0017 (a third of the limit) and above twice the floor.
#   Choice: the fastest arm inside all limits on both texts; it then goes through qual1 b to d.
#   A page fault: compare the address with the TILE MEMORY lines. End of pxg (or of any packed buffer) again = the cause named on 25 Dec is refuted or incomplete.
cd "$(dirname "$0")"; . ./env.sh; B=${BUILD:-pre43}; I=$PWD/ced/in; T=$PWD/$B/iq_tile_prefill
A=${ARMS:-fa:384,fa:384:10000,fa:384:ff,fa:384:1fe,fa:384:3fc0,fa:384:20000!,fa:384:30000!,fa:384:fe!,fa:384:1!,fa:384:2!,fa:384:4!,fa:384:8!,fa:384:30!,fa:384:40!,fa:384:80!}; IN=${TEXTS:-$I/story-en.in,$PWD/in/needle4k-50.in}; Z=${REST:-6}
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_REPS=0 VJ_IQ_PAUSE_SEC=$Z)
if [[ $1 == dry ]]; then env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 2>&1 | grep -v manifest | tail -3 | cut -c1-200; exit ${PIPESTATUS[0]}; fi
[[ -n $1 ]] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Finds which part of the 8-bit prompt math changes the answers, compared with the natural rounding noise of the model, and repeats the text that stopped with a memory fault" qual2 -- env "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 > qual2.out 2>&1; r=$?; echo "qual2 rc=$r"; grep -aE "MEASURED (CED|ced)|TILE MEMORY|FAULT|FAIL|STOPPED" cards/qual2.log | cut -c1-420; exit $r
