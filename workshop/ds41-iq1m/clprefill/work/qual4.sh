#!/bin/bash
# qual4.sh ROUTE... | dry : (coordinator) the chosen version 1fe on the seven texts that qual3 did not cover, float, 1fe and ONE nudge (float, last bit of one input per word). One load, no speed rounds.
# READ LIKE THIS, fixed before the run: limits of qual1.sh unchanged, per text and over all eight texts (520 positions, story-en from qual3; the needle is extra).
#   The nudge is counted the same way beside it. It explains, it raises no limit. If 1fe breaks a limit that the nudge breaks too, the limit cannot tell the two apart
#   on that text: then the USER decides with both rows of numbers. If 1fe breaks one that the nudge keeps, 1fe has failed there.
cd "$(dirname "$0")"; . ./env.sh; B=pre44; I=$PWD/ced/in; T=$PWD/$B/iq_tile_prefill
IN=$I/story-de.in,$I/code-py.in,$I/code-cpp.in,$I/man-de.in,$I/errors-en.in,$I/code-py2.in,$I/licence-en.in
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=fa:384,fa:384:1fe,fa:384:20000 VJ_IQ_REPS=0 VJ_IQ_PAUSE_SEC=3)
if [[ $1 == dry ]]; then env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 2>&1 | grep -v manifest | tail -2 | cut -c1-200; exit ${PIPESTATUS[0]}; fi
[[ -n $1 ]] || { echo "route missing"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Checks on seven more texts whether the more precise fast version of prompt reading changes the answers more than normal rounding does" qual4 -- env "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 0 > qual4.out 2>&1; r=$?; echo "qual4 rc=$r"; exit $r
