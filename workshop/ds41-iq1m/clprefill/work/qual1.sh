#!/bin/bash
# qual1.sh a|b|c|d dry | ROUTE... : one run = speed, KL, top-1 with margins and the real inputs of the Q5_K products.
# Whole prompt with 8-bit products against the SAME replay 384 with float products. ROUTE: the card.sh arguments of the gate the coordinator chooses, e.g. -p SLUG.
#   a: speed (5 alternating rounds), input dump, story-en, needle 4,032    b: story-de code-py code-cpp    c: man-de errors-en code-py2 (licence-en with d)
# FAILURE, fixed before the first run (float replay 384 is the reference):
#   1. any changed top-1 where the reference preferred its choice by 0.5 logits or more
#   2. more than 1 percent changed top-1 over all texts (5 of 520)
#   3. mean KL over all positions above 0.005 nats, or one position above 0.1 (the shortcut itself: mean 0.00005 to 0.0017, max 0.009)
#   4. the needle is not found, or loss of any text worse by more than 0.02 nats
#   5. whole prompt less than 150 ms faster than float replay 384 (then the switch is not worth an approximation)
# If 1 to 4 fails with all shapes on: repeat one text with masks 1, 2, 4, 8, 10, 20, 40, 80 and leave the bad shape out; xerr.py on the dump names it.
cd "$(dirname "$0")"; . ./env.sh; B=${BUILD:-pre41}; I=$PWD/ced/in; T=$PWD/$B/iq_tile_prefill; M=${MASK:-ff}; A="fa:384,fa:384:$M"; R=0; Z=6; Q=0; X=
case $1 in
 a) IN=$I/story-en.in,$PWD/in/needle4k-50.in; R=5; X=VJ_IQ_XDUMP=$PWD/q8dot/inputs.bin; D="Compares prompt answers and speed with 8-bit inputs against full precision, first text and the 4,032-token needle";;
 b) IN=$I/story-de.in,$I/code-py.in,$I/code-cpp.in; D="Compares prompt answers with 8-bit inputs against full precision, texts 2 to 4 of 8";;
 c) IN=$I/man-de.in,$I/errors-en.in,$I/code-py2.in; D="Compares prompt answers with 8-bit inputs against full precision, texts 5 to 7 of 8";;
 d) IN=$I/licence-en.in; D="Compares prompt answers with 8-bit inputs against full precision, text 8 of 8";;
 *) exit 2;;
esac
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=$A VJ_IQ_REPS=$R VJ_IQ_PAUSE_SEC=$Z $X)
ROUTE=("${@:2}")
if [[ $2 == dry ]]; then env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 $Q 2>&1 | grep -v manifest | tail -3 | cut -c1-200; exit ${PIPESTATUS[0]}; fi
[[ -n $2 ]] || { echo "route missing"; exit 2; }
VJ_LANE=clprefill ../../card.sh "${ROUTE[@]}" -c 0,1,2 -t 300 -d "$D" qual1$1 -- env "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 $Q > qual1$1.out 2>&1; r=$?; echo "qual1$1 rc=$r"; grep -aE "MEASURED (CED|ced|tile|input)|FAIL|STOPPED" cards/qual1$1.log | cut -c1-330
[[ $1 == a && -s q8dot/inputs.bin ]] && /srv/dev/opt/venvs/ds41-ref/bin/python q8dot/xerr.py q8dot/inputs.bin; exit $r
