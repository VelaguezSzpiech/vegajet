#!/bin/bash
# simprod.sh   products of the draft step, seven rows (now) against three rows, simulator, card 0 sizes, zero weights
b=/srv/dev-bulk/builds/hy41/draft2/tp; f=/srv/dev/projects/irongate/sim/forecast; L=/srv/dev/projects/hy41-flash/light.sh; export SIM_WORKERS=4
r() { echo "== $*"; timeout 600 $L $f $b/hy41_draft3_sim $b/mod "$@" 2>&1 | grep -E 'vj_hy41|rc=|sim:|paus' | grep -v SIM | cut -c1-200; }
if [ $# -gt 0 ]; then r "$@"; exit; fi
r vj_hy41_draft_mm7l8p 512 1 7 3072 3072 3072
r vj_hy41_draft_mm3l8p 512 1 3 3072 3072 3072
r vj_hy41_draft_mm3lS4 256 4 3 3072 3072 3072
r vj_hy41_draft_mm7l8p 512 1 7 3072 3072
r vj_hy41_draft_mm3l8p 512 1 3 3072 3072
r vj_hy41_draft_mm3lS4 256 4 3 3072 3072
r vj_hy41_draft_mm7l 256 1 7 2816 3072
r vj_hy41_draft_mm3lS4 256 4 3 2816 3072
r vj_hy41_draft_mm7l8p 512 1 7 3072 1024 576 2816
r vj_hy41_draft_mm3l8p 512 1 3 3072 1024 576 2816
r vj_hy41_draft_mm3lS4 256 4 3 3072 1024 576 2816
