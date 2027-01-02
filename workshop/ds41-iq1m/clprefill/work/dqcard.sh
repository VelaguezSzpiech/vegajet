#!/bin/bash
# dqcard.sh NAME | --cpu | today NAME : ('today' = only the present kernels at 2 to 6 rows, a diagnosis without comparison; gives the proof its measured now_us)
#  ONE card (0), real weights of card 0: today's Q5_K kernels against the p8 layout with whole-line scalar requests, alternating pairs, bits compared. Seconds of card time.
# READ LIKE THIS, fixed on 2026-12-25 before the run. Median paired gain per launch, us (forecast DERIVED, dq/pass.py):
#   card 0 alone, forecast / likely   2 rows        3 rows        4 rows        5 rows        6 rows
#   q_b                              15.8 / 12.8   15.8 / 12.3   16.8 / 12.9   16.8 / 11.4   16.2 / 10.4  
#   o_a                              12.6 /  9.7    9.4 /  5.8    9.5 /  5.1    7.1 /  1.5    3.5 / -2.9  
#   o_b                              13.9 / 10.2   11.0 /  6.8    8.9 /  3.7   12.8 /  7.0    9.5 /  3.1  
#   sum                              42.2 / 32.8   36.2 / 24.8   35.2 / 21.7   36.7 / 19.8   29.2 / 10.6     (no state mix in this test: at six rows it costs 9 us of the sum in the pass)
# REFUTED if any bit differs, if the memory fault at o_a, six rows, comes back, or if the three gains at 3 rows add up to less than 26 us (= 1,000 us per pass: x 40 layers x 0.949).
# The claim is the likely case: 943 us per pass at 3 rows. The real mix of 53 multi-row passes (9/20/12/8/4) decides about the merge. If the three gains at 6 rows add up to less than 8 us, passes with six rows get slower.
# One row was measured before (p8-card1: -5.8 us q_b, -1.6 o_a) and is in this run as the check of the method.
set -euo pipefail; O=; [[ ${1:-} == today ]] && { O=1; shift; }; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=${1:?NAME or --cpu}; D=/srv/dev-bulk/builds/ds41-iq1m-clprefill/${DQ:-d2}
(cd $D/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
cmd=(taskset -c 9-11,21-23 env VJ_STEP_TIMELINE=1 VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 ROWS=$([[ $O ]] && echo 2,3,4,5,6 || echo 1,2,3,4,5,6) ${O:+TODAY=1} PAIRS=41 "$D/p8card" "$D/mod")
DRY=1 "${cmd[@]}"; python3 -I "$P/preflight.py" "${cmd[@]}"; python3 -B $P/fault_gate.py check clprefill "${cmd[@]}"; [[ $N == --cpu ]] && exit 0
if [[ $O ]]; then VJ_LANE=clprefill "$P/card.sh" -c 0 -t 60 -m "trace: time of the present dense kernels at 2 to 6 rows, no new kernel is launched" -d "How long do the present attention matrix kernels take for two to six words at once?" "$N" -- "${cmd[@]}"; exit; fi
VJ_LANE=clprefill "$P/card.sh" -c 0 -t 60 -p dense-p8-lines -d "Are the three attention matrices faster and bit-equal in the new storage layout for two, three and six words at once, now that the inputs are read in whole lines?" "$N" -- "${cmd[@]}"
