#!/bin/bash
set -eu
W=/srv/dev/projects/hy41-flash/dsexp/work
H="$W/tab_hs.sh"
run() { d=$1; n=$2; shift 2; ../../light.sh "$H" "$d" "$n" "$@" >> "$W/tab_build.log" 2>&1; }
run gu21v64 iq3s_tabg -DVJ_HY_FMT=21 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3s_tabg -DVJ_HY_TAB_GLOBAL -DVJ_HY_VGPR=64
run down21v64 down21 -DVJ_HY_FMT=21 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3s_tabg -DVJ_HY_TAB_GLOBAL -DVJ_HY_VGPR=64
run gu22v64 iq2s -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s -DVJ_HY_IQ2_DICT -DVJ_HY_TAB_GLOBAL -DVJ_HY_VGPR=64
run down18v64 down18 -DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3xxs -DVJ_HY_TAB_GLOBAL -DVJ_HY_VGPR=64
