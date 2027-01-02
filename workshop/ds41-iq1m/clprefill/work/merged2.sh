#!/bin/bash
# merged2.sh cpu|run   checks of iq1m/clprefill-staging on staging 9caa4166 (mega12): token step exact at one and six rows (base and mega12 selection)
# at 1,200 tokens, and a short prompt check. Both jobs are handed in together so that they share one load. No speed claim.
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; B=$W/pre25; . ./env.sh; P=/srv/dev/projects/ds41-iq1m; L=$P/iq1s/work/place/S302.place
M=$(realpath $P/clmega/work/mod/m10); T=$P/main/work/t26/in26/fit-code.in
[[ $(<"$B/commit") == $(git -C stg rev-parse HEAD) && ! -s $B/diff ]]
git -C stg merge-base --is-ancestor overnight/staging HEAD
for m in "$B/mod" "$M"; do (cd "$m" && awk '{print $1"  "$NF}' SHA256SUMS | sha256sum -c --quiet); done
step=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_IQ_SWEEP_OPTS=0x6497ffe,0x1f597ffe VJ_IQ_SWEEP_OPTS_M1=0x6497ffe,0x1f597ffe VJ_IQ_SWEEP_OPTS_M6=0x44b5ffe,0x1f5b5ffe
  VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=6 "$B/iq" --no-fallback)
tile=(env VJ_CODE_VRAM=1 VJ_IQ_TILE_PIPE_AB=1 VJ_IQ_REPS=2 "$B/iq_tile_prefill" "$G" "$L" "$B/mod" "$W/in/fit-code.in" 1280 1200)
"${step[@]}" --dry "$G" "$L" "$M" "$T" 1200 | tail -1 | cut -c1-120
python3 -I "$P/preflight.py" "${step[@]}" --verify-sweep "$G" "$L" "$M" "$T" 1200; python3 -I "$P/preflight.py" "${tile[@]}"
[[ $1 == run ]] || exit 0
card() { n=$1; shift; for i in $(seq 120); do rc=0; VJ_LANE=clprefill "$P/card.sh" -c 0,1,2 -t 290 "$@" > $n.out 2>&1 || rc=$?; grep -qE "goes first|try later|already has" $n.out || break; sleep 20; done; echo "$n rc=$rc"; return $rc; }
card mstep25 -m "exact: merged build on mega12, token step at one and six rows, before staging moves; no speed claim" -d "Checks that the merged build still gives exact answers for one and six rows at 1200 tokens" mstep25 -- "${step[@]}" --verify-sweep "$G" "$L" "$M" "$T" 1200 & a=$!
sleep 3
card mtile25 -m "exact: merged build on mega12, prompt tile bit-identical to the old order, before staging moves; no speed claim" -d "Checks that the merged build reads a 1200-token prompt with the same bits as the old order" mtile25 -- "${tile[@]}" & b=$!
s=0; wait $a || s=1; wait $b || s=1; exit $s
