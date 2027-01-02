#!/bin/bash
# four settings, one process each; stops at the first failure
D=/srv/dev/projects/ds41-iq1m/clstep/work/lb
for c in "host 0 0" "args 1 0" "ring 0 1" "both 1 1"; do set -- $c
 env VJ_VRAM_KERNARG=$2 VJ_VRAM_AQL_RING=$3 $D/lb3 $D/mod $1 || exit 1; sleep 1; done
