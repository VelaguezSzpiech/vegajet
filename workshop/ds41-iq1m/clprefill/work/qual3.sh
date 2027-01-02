#!/bin/bash
# qual3.sh ROUTE... | dry : the chosen version 1fe (4096 in two planes, all other shapes 8-bit) against float, replay 384. One load.
# Order: story-en: float, 1fe, nudges 2 and 3; needle at 4,032 words: float, 1fe; then story-en again, 4 alternating rounds float/1fe for the time.
# READ LIKE THIS, fixed before the run. Limits of qual1.sh, unchanged, 1fe against float replay 384:
#   1. any changed top-1 where the reference preferred its choice by 0.5 logits or more    2. more than 1 percent changed top-1 over all texts of
#   qual1 a to d (5 of 520); this run has 130 positions and reports the count for that sum    3. mean KL above 0.005 or one position above 0.1
#   4. the needle is not found, or the loss of a text worse by more than 0.02    5. less than 150 ms gained
#   Nudges (float, last bit of one input per word flipped) explain the noise floor, they raise no limit. Nudge 1 of qual2: mean 0.0032, max 0.018.
#   The times at the end are NO CREDIT: no merge and no record rests on them.
cd "$(dirname "$0")"; . ./env.sh; B=${BUILD:-pre44}; I=$PWD/ced/in; T=$PWD/$B/iq_tile_prefill
A=${ARMS:-fa:384,fa:384:1fe,fa:384:20000!,fa:384:30000!}; IN=${TEXTS:-$I/story-en.in,$PWD/in/needle4k-50.in,$I/story-en.in}
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_TIMED=2 VJ_IQ_REPS=${REPS:-4} VJ_IQ_PAUSE_SEC=${REST:-6})
if [[ $1 == dry ]]; then env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/${MODS:-$B/mod}" "$IN" 1280 0 2>&1 | grep -v manifest | tail -3 | cut -c1-700; exit ${PIPESTATUS[0]}; fi
[[ -n $1 ]] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Checks whether the more precise fast version of prompt reading changes the answers, on a story and on a long text with a hidden fact, then times it" qual3 -- env "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 > qual3.out 2>&1; r=$?; echo "qual3 rc=$r"; grep -aE "MEASURED (CED|ced)|FAULT|FAIL|STOPPED|refused" cards/qual3.log | cut -c1-420; exit $r
