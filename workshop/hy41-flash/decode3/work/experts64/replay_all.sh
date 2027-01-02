#!/bin/bash
# replay_all.sh   all layers one after the other: both position ranges, up and down
W=$(cd "$(dirname "$0")" && pwd); for l in 10 20 30 3 17; do for s in 0d 0u 6d 6u; do [ $l = 30 ] && [[ $s = 6* ]] && continue; $W/replay_wide.sh $l replay_${l}_$s.log $s; done; done
