#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
python3 - <<'PY'
from pathlib import Path
# Use only the numerical portion of the batch test, substituting the macro's direct selection path in the CPU twin.
s=Path('../repo/tests/test_ds41_verify_batch_attn.cpp').read_text().split('namespace vegajet::vmengine {')[0]
h=Path('ops/kernels/vj_ds41_verify_csa_attn_m.hiph').read_text().replace('#ifndef VJ_MACRO_WOA\n    if (!short_idx)', '#if 0\n    if (!short_idx)').replace('#ifdef VJ_MACRO_WOA\n        // Each selected', '#if 1\n        // Each selected')
s=s.replace('#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"',h)
Path('tmp/attn.cpp').write_text(s+'\nint main(){for(unsigned M:{4u,6u}){ numerical(20,M); numerical(126,M,true,1,true,true); numerical(1150,M); }}\n')
PY
for t in macro_chain6 sol_v2 ar_v5 macro_fuse gu_woa_v3 attn; do
 src=../repo/tests/test_ds41_verify_${t}_cpu.cpp
 case $t in macro_chain6) src=tests/test_ds41_verify_macro_chain6_cpu.cpp;; gu_woa_v3) src=../repo/tests/test_ds41_verify_gu_woa_v3.cpp;; attn) src=tmp/attn.cpp;; esac
 echo "== $t"
 nice -n15 ../bin/g++ -O2 -std=c++17 -ffp-contract=off -pthread -I. -I../repo -I../repo/include -Iops/kernels -I../repo/build-gpu/generated "$src" -L../repo/build-gpu -Wl,--start-group -lvegajet_models -lvegajet_core -lvj_planner -Wl,--end-group -fopenmp -ldl -o tmp/$t
 nice -n15 tmp/$t
 echo "PASS $t"
done
