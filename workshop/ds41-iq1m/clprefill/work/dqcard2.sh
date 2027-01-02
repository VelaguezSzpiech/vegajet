#!/bin/bash
# dqcard2.sh NAME | --cpu : ONE card (0), real weights of card 0: today's Q5_K kernels against p8 with scratch lines written whole (build d3, 9e275758), 1 to 6 rows, alternating pairs, bits compared. Seconds of card time.
# RULE, fixed on 2026-12-26 before any run, as a program: python3 dq/read2.py cards/NAME.log
# REFUTED if any bit changes or a memory fault comes, if the mix 9/20/12/8/4 of 2/3/4/5/6 rows gains less than 1,000 us per pass from the times of this run, or if 5 or 6 rows are not faster than today (sum of the three matrices).
#   sum per layer, card 0, us    today MEASURED   first form MEASURED   this form
#   2, 3, 4 rows                 105 111 123      81 85 91              the same code as the first form
#   5 rows                       141.9            159.7                 111.8 FORECAST
#   6 rows                       150.6            164.3                 118.6 FORECAST (+9 for the separate state mix in the pass)
#   mix, per pass                                 676 gained            1,081 gained (934 if 5 and 6 rows are 15 % slower, 1,179 if 10 % faster)
# Cards 1 and 2 are DERIVED from card 0. One row is information only: live o_a + o_b run as one joined kernel, about 0.24 ms per step (DERIVED).
set -euo pipefail; O=; [[ ${1:-} == today ]] && { O=1; shift; }; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=${1:?NAME or --cpu}; D=/srv/dev-bulk/builds/ds41-iq1m-clprefill/${DQ:-d3}
(cd $D/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
cmd=(taskset -c 9-11,21-23 env VJ_STEP_TIMELINE=1 VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 ROWS=$([[ $O ]] && echo 2,3,4,5,6 || echo 1,2,3,4,5,6) ${O:+TODAY=1} PAIRS=41 "$D/p8card" "$D/mod")
DRY=1 "${cmd[@]}"; python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B $P/fault_gate.py check clprefill "${cmd[@]}"; [[ $N == --cpu ]] && exit 0
if [[ $O ]]; then VJ_LANE=clprefill "$P/card.sh" -c 0 -t 60 -m "trace: time of the present dense kernels at 2 to 6 rows, no new kernel is launched" -d "How long do the present attention matrix kernels take for two to six words at once?" "$N" -- "${cmd[@]}"; exit; fi
VJ_LANE=clprefill "$P/card.sh" -c 0 -t 60 -p dense-p8-whole-lines -d "Are the three attention matrices also faster for five and six words at once, now that the scratch memory is written in whole lines?" "$N" -- "${cmd[@]}"
