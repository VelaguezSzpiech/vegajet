#!/bin/bash
# pack1_build_all.sh: compile the six packed arms tested by this round (one light lock per compile).
set -eu
W=/srv/dev/projects/hy41-flash/dsexp/work
H="$W/pack1_hs.sh"
run() { echo "== $*"; ${LOCK:-../../light.sh} "$H" "$@"; }
run c1  gu22   -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s
run d1  gu22d  -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_IQ2_DICT
run ro1 gu22ro -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_READONLY
run dro1 gu22dro -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_IQ2_DICT -DVJ_HY_READONLY
run c1  gu16   -DVJ_HY_FMT=16 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2xxs
run c1  gu18   -DVJ_HY_FMT=18 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3xxs
run c1  down18 -DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3xxs
