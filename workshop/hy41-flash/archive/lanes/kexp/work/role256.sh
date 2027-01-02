#!/bin/bash
set -eu
for pair in '23 iq4xs' '18 iq3xxs' '21 iq3s' '16 iq2xxs' '22 iq2s'; do
 read -r f n <<< "$pair"
 for d in 0 1; do
  o=gu; if ((d)); then o=down; [[ $f == 16 || $f == 22 ]] && continue; fi
  echo "role256 $o$f"
  flags=-DVJ_HY_EXP_256
  if [[ $f == 22 ]]; then flags+=' -DVJ_HY_IQ2_DICT'; fi
  if [[ $1 == hip ]]; then
   ../../light.sh ./hs.sh role256 "$o$f" ../../tests/hy41_exp_role.hip -DVJ_HY_FMT=$f -DVJ_HY_DOWN=$d -DVJ_HY_AHEAD=1 -DVJ_HY_NAME=vj_hy41_${o}_row1_$n $flags
  else
   CASES=$f$d PREFIX=r256 FLAGS="-DTEST_EXP_ROLE $flags" SCALES=1e-5 bash cpu5.sh
  fi
 done
done
