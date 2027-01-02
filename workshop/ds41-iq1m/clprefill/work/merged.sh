#!/bin/bash
# merged.sh cpu|tile|step1200|step16   checks of the merge commit itself (branch iq1m/clprefill-staging) before staging moves. No speed claim.
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; B=$W/${B:-pre24}; . ./env.sh; P=/srv/dev/projects/ds41-iq1m
[[ $(<"$B/commit") == $(git -C stg rev-parse HEAD) && ! -s $B/diff ]]
(cd "$B/mod" && awk '{print $1"  "$NF}' SHA256SUMS | sha256sum -c --quiet)
M=$(realpath $P/clmega/work/mod/m9) # 96 modules byte-identical to the fresh build of the merge, 17 optional ones not in its build list
T=$P/main/work/t26/in26/fit-code.in
step() { # as mega9: mega6 selection, plus mix pair, plus one launch for all six rows
  echo env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=3 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 \
    VJ_IQ_SWEEP_OPTS=0x6497ffe,0xe497ffe,0xe497ffe VJ_IQ_SWEEP_OPTS_M1=0x6497ffe,0xe497ffe,0xe497ffe VJ_IQ_SWEEP_OPTS_M6=0x44b5ffe,0x64b5ffe,0xe4b5ffe \
    VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=6 "$B/iq" --no-fallback; }
tile=(env VJ_CODE_VRAM=1 VJ_IQ_TILE_PIPE_AB=1 VJ_IQ_REPS=3 "$B/iq_tile_prefill" "$G" "$P/iq1s/work/place/S302.place" "$B/mod" "$W/in/fit-code.in" 1280 1200)
N=${2:-}
card() { VJ_LANE=clprefill "$P/card.sh" -c 0,1,2 -t 290 "$@"; }
case $1 in
 cpu) $(step) --dry "$G" "$P/iq1s/work/place/S302.place" "$M" "$T" 1200; $(step) --dry "$G" "$P/iq1s/work/place/S302.place" "$M" "$T" 16
      python3 -I "$P/preflight.py" "${tile[@]}"; python3 -I "$P/preflight.py" $(step) --verify-sweep "$G" "$P/iq1s/work/place/S302.place" "$M" "$T" 1200;;
 tile) card -m "exact: merged build, prompt tile bit-identical to the old tile order, before staging moves" -d "Checks that the merged build reads a 1200-token prompt with the same bits as the old order, with the time of both in one load" "$N" -- "${tile[@]}";;
 step1200|step16) p=${1#step}; card -m "exact: merged build, token step at one and six rows, before staging moves; no speed claim" -d "Checks that the merged build still gives exact answers for one and six rows at position $p" "$N" -- $(step) --verify-sweep "$G" "$P/iq1s/work/place/S302.place" "$M" "$T" "$p";;
esac
