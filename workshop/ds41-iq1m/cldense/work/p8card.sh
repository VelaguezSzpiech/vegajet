#!/bin/bash
# p8card.sh --cpu|NAME   one card, real weights of card 0: today's kernels against p8, alternating, one and six rows. Seconds of card time.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=${1:?--cpu or run name}
(cd mod/p2 && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
cmd=(taskset -c 9-11,21-23 env VJ_STEP_TIMELINE=1 VJ_VA_SLIDE=1 VJ_QUEUE_FLUSH=1 ROWS=1,6 PAIRS=41 "$PWD/p8/card/p8card" "$PWD/mod/p2")
DRY=1 "${cmd[@]}"; python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N == --cpu ]] && exit 0
VJ_LANE=cldense "$P/card.sh" -c 0 -t 60 -p dense-p8 -d "${VJ_DESC:-Are the three attention matrices faster and bit-equal in the new storage layout on a real card, for one and for six words at once?}" "$N" -- "${cmd[@]}"
