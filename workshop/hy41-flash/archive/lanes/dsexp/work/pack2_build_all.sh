#!/bin/bash
# pack2_build_all.sh: look-ahead 2 variants of the small packed arms, CPU-checkable next round.
set -eu
W=/srv/dev/projects/hy41-flash/dsexp/work
H="$W/pack2_hs.sh"
run() { echo "== $*"; ../../heavy.sh "$H" "$@"; }
run a2_gu22   gu22   -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=2 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s
run a2_gu22d  gu22d  -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=2 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_IQ2_DICT
run a2_gu16   gu16   -DVJ_HY_FMT=16 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=2 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2xxs
run a2_gu18   gu18   -DVJ_HY_FMT=18 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=2 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3xxs
run a2_down18 down18 -DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=2 -DVJ_HY_NAME=vj_hy41_down_row1_iq3xxs
