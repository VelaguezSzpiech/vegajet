#!/bin/bash
set -eu
W=/srv/dev/projects/hy41-flash/dsexp/work
H="$W/pack8_hs.sh"
run() { d=$1; n=$2; shift 2; f=/srv/dev-bulk/builds/hy41/dsexp/pack8/hs/$d/$n.hsaco; [ -f "$f" ] && return 0; ../../light.sh "$H" "$d" "$n" -DVJ_HY_AHEAD=1 -DVJ_HY_VGPR=64 -DVJ_HY_PAIR2=1 "$@" >> "$W/pair2_build.log" 2>&1; }
run gu23 iq4xs -DVJ_HY_FMT=23 -DVJ_HY_DOWN=0 -DVJ_HY_NAME=vj_hy41_gu_row1_iq4xs_p2
run down23 down23 -DVJ_HY_FMT=23 -DVJ_HY_DOWN=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq4xs_p2
run gu21 iq3s -DVJ_HY_FMT=21 -DVJ_HY_DOWN=0 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3s_p2
run down21 down21 -DVJ_HY_FMT=21 -DVJ_HY_DOWN=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3s_p2
run gu18 iq3xxs -DVJ_HY_FMT=18 -DVJ_HY_DOWN=0 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3xxs_p2
run down18 down18 -DVJ_HY_FMT=18 -DVJ_HY_DOWN=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3xxs_p2
run gu16 iq2xxs -DVJ_HY_FMT=16 -DVJ_HY_DOWN=0 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2xxs_p2
run gu22 iq2s -DVJ_HY_FMT=22 -DVJ_HY_DOWN=0 -DVJ_HY_NAME=vj_hy41_gu_row1_iq2s_p2 -DVJ_HY_IQ2_DICT
