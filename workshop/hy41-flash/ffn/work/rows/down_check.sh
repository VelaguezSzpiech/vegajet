#!/bin/bash
# down_check.sh   barrier check and rounding check of the built k-row down kernels against the one-row kernels
cd "$(dirname "$(readlink -f "$0")")"; O=/srv/dev-bulk/builds/hy41/ffn; T=../../../split/src/tools; M=$O/join/mod-next
for p in "iq3s down21" "iq4xs down23" "iq3xxs down18"; do set -- $p; n=vj_hy41_down_rows_$1
  k=$(/opt/rocm-6.4.1/llvm/bin/llvm-readelf -sW $M/$2.hsaco | awk '/\.kd$/{sub(".kd","",$NF);print $NF;exit}')
  python3 -B $T/hy41_barrier_check.py $O/rows/down/$n.hsaco | cut -c1-230; python3 -B $T/hy41_fp_check.py $O/rows/down/$n.hsaco:$n $M/$2.hsaco:$k | cut -c1-330; done
