#!/bin/bash
# own1.sh ROUTE... | dry : prompt package, switches 8000 (word memory by owner), 10000 (streams card to card at layer 20), 20000 (start with host threads). Prompt 1,200, replay 384, one load.
# First every arm once with 64 following steps: arms with the same products (float with float, 1fe with 1fe) must be identical bit by bit, else the tool stops. Then alternating rounds for the time.
# Arms: 0 float | 1 float+8000 | 2 float+8000+10000+20000 | 3 1fe | 4 1fe+8000 | 5 1fe+8000+10000+20000
# READ LIKE THIS, fixed on 2026-12-25 before the run (python3 own1_read.py cards/own1.log): differences inside a round, median over the COMPLETE rounds; fewer than 3 complete rounds = no result.
# A gain is SETTLED when the median is at least 10 ms (limit of the user for the prompt) and every round is faster. REFUTED means below the number in the last column; in between: open, stays off.
#   difference   what                         forecast (DERIVED)     refuted_if the median gain is below
#   1 - 0        float, 8000                  -15.3 ms               8   (the forecast is below the model error of 30.4 ms: no claim in the proof)
#   2 - 1        float, 10000 + 20000         -16.4 - 10 = -26       10  (rides along, no credit)
#   2 - 0        float, all three             -42                    21
#   4 - 3        1fe, 8000                    -40.6, claimed -32.5   20  (iq-tile-engram-own)
#   5 - 4        1fe, 10000 + 20000           -26                    10  (rides along, no credit)
#   5 - 3        1fe, all three               -67                    33
# Any differing bit refutes the switches of that arm. 10000 and 20000 are timed together; the parts start= and handover= of the lines show each one.
# FLOAT COUNTS ON ITS OWN. The 1fe rows are usable only if the last quality run passes (ced/verdict.py on qual5.tsv); this run says nothing about the quality of 1fe.
cd "$(dirname "$0")"; . ./env.sh; B=${BUILD:-pre48}; I=$PWD/ced/in; T=$PWD/$B/iq_tile_prefill
A=${ARMS:-fa:384,80fa:384,380fa:384,fa:384:1fe,80fa:384:1fe,380fa:384:1fe}; IN=${TEXTS:-$I/story-en.in,$I/story-en.in}
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_TIMED=${TIMED:-6} VJ_IQ_REPS=${REPS:-4} VJ_IQ_COOL=56,64 VJ_IQ_UNTIL_SEC=275,168)
[[ " ${*:2} " == *" dry "* ]] && { echo "dry is no route"; exit 2; }
if [[ $1 == dry ]]; then env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 2>&1 | grep -v manifest | tail -5 | cut -c1-400; exit ${PIPESTATUS[0]}; fi
[[ -n $1 ]] || { echo "route missing (coordinator only)"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Measures a prompt of 1200 words with three faster steps: own part of the word memory on every card, direct transfer between cards, quicker start; checks that no answer changes" own1 -- env "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 > own1.out 2>&1; r=$?; echo "own1 rc=$r"; grep -aE "FAULT|FAIL|STOPPED|refused|REFUSED|differ|identical" cards/own1.log own1.out | cut -c1-300 | head -20; [ -f cards/own1.log ] && python3 own1_read.py cards/own1.log; exit $r
