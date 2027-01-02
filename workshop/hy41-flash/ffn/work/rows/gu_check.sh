#!/bin/bash
# gu_check.sh   barrier check and rounding check of the k-row gate/up kernels. Reference of the rounding: one-row gate/up and one-row down together (its split of a * weight).
cd "$(dirname "$(readlink -f "$0")")"; O=/srv/dev-bulk/builds/hy41/ffn; T=../../../split/src/tools; M=$O/join/mod-next
for p in "iq4xs gu23" "iq3s gu21" "iq2s gu22" "iq3xxs gu18" "iq2xxs gu16"; do set -- $p; n=vj_hy41_gu_rows_$1
  k=$(/opt/rocm-6.4.1/llvm/bin/llvm-readelf -sW $M/$2.hsaco | awk '/\.kd$/{sub(".kd","",$NF);print $NF;exit}')
  python3 -B $T/hy41_barrier_check.py ${MODS:-$O/rows/gu}/$n.hsaco | cut -c1-230; python3 -B $T/hy41_fp_check.py ${MODS:-$O/rows/gu}/$n.hsaco:$n $M/$2.hsaco:$k | cut -c1-600; done
