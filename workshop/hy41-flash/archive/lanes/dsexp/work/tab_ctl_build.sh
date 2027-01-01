#!/bin/bash
set -eu
W=/srv/dev/projects/hy41-flash/dsexp/work
H="$W/tab_hs.sh"
run() { d=$1; n=$2; shift 2; f=/srv/dev-bulk/builds/hy41/dsexp/pack4/hs/$d/$n.hsaco; [ -f "$f" ] && return 0; ../../light.sh "$H" "$d" "$n" "$@" >> "$W/tab_build_ctl.log" 2>&1; }
run ctlg23 iq4xs -DVJ_HY_FMT=23 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq4xs
run ctld23 down23 -DVJ_HY_FMT=23 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq4xs
run ctlg21 iq3s -DVJ_HY_FMT=21 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_gu_row1_iq3s
run ctld21 down21 -DVJ_HY_FMT=21 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_down_row1_iq3s
