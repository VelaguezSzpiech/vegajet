#!/bin/bash
set -eu
for d in 0 1; do
 o=gu; if ((d)); then o=down; fi
 echo "role60 $o"
 if [[ $1 == hip ]]; then
  ../../light.sh ./hs.sh r60 "$o"23 ../../tests/hy41_exp_role.hip -DVJ_HY_FMT=23 -DVJ_HY_DOWN=$d -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_${o}_row1_iq4xs -DVJ_HY_EXP_256 -DVJ_HY_EXP_60
 else
  CASES=23$d PREFIX=r60 FLAGS='-DTEST_EXP_ROLE -DVJ_HY_EXP_256 -DVJ_HY_EXP_60' bash cpu5.sh
 fi
done
