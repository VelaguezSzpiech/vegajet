#!/bin/bash
set -eu
until grep -q ' hc137 PASS ' NOTES.md; do if test -s hc137.rc && ! grep -qx 0 hc137.rc; then exit 1; fi; sleep 8; done
bash step37.sh hc437 hc_raw_first_m4 'q4: issue HC check inputs ahead of gate weights, preserving stream order' VJ_Q4_OLD_HC4=1
bash step37.sh down137 hc_down_tile1 'q4: share raw HC activation between two four-wave outputs' VJ_Q4_OLD_DOWN1=1
bash step37.sh dn437 check_dn 'q4: parallelize grouped down quantization and issue one row per octet for checks' VJ_Q4_OLD_CHECK_DN=1
bash step37.sh set137 set1_tile 'q4: stage raw sibling activation once for four output waves' VJ_Q4_OLD_SET1=1
echo COMPLETE
