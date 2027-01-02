#!/bin/bash
set -eu
B=/srv/dev-bulk/builds/hy41/kexp
for pair in '18 iq3xxs' '22 iq2s' '16 iq2xxs' '21 iq3s' '23 iq4xs'; do
 read -r f n <<< "$pair"
 for d in 0 1; do
  o=gu; if ((d)); then o=down; [[ $f == 16 || $f == 22 ]] && continue; fi
  for a in ${ARMS:-c1 ro1}; do
   flags=(); [[ $a == *p1 ]] && flags+=(-DVJ_HY_PLANES); [[ $a == ro1 || $a == rop1 ]] && flags+=(-DVJ_HY_READONLY)
   echo "$a $o$f"
   if [[ $a == role* && $f == 22 ]]; then flags+=(-DVJ_HY_IQ2_DICT); fi
   ../../light.sh ./hs.sh "$a" "$o$f" "${SRC:-vj_hy41_exp_row1.hip}" -DVJ_HY_FMT=$f -DVJ_HY_DOWN=$d -DVJ_HY_AHEAD=${a: -1} -DVJ_HY_NAME=vj_hy41_${o}_row1_$n "${flags[@]}"
  done
 done
done
