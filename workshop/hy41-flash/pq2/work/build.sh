#!/bin/bash
# build.sh [kernel files]: code objects of this lane into /srv/dev-bulk/builds/hy41/pq2/mod, with the strict check. CPU only.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$W/../src; O=/srv/dev-bulk/builds/hy41/pq2/mod; mkdir -p $O; L=/opt/rocm-6.4.1/lib/llvm/bin
for k in ${@:-split}; do
  S=$S O=$O $W/../../prefill/work/build.sh ops/kernels/vj_hy41_prefill_$k.hip
  python3 -B $S/tools/vj_strict_gate.py --max-vgpr 64 $O/vj_hy41_prefill_$k.hsaco
done
if [[ " ${*:-split} " == *" split "* ]]; then python3 -B $S/tools/hy41_tx_order.py $O/vj_hy41_prefill_split.s vj_hy41_pre_move_tx vj_hy41_pre_gemm_multi_cut; fi
