#!/bin/bash
set -euo pipefail
export TMPDIR=/srv/dev-bulk/builds/hy41/ffn/next/join OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_pick_shared.cpp -o "$TMPDIR/real_shared"
nice -n 19 ionice -c3 python3 -IB - <<'PY' | "$TMPDIR/real_shared"
import sys
sys.path.insert(0,'../../math/work')
import gg,numpy as np
m=[]
for name in ('ffn_gate_shexp.weight','ffn_up_shexp.weight'):
    n='blk.30.'+name
    dims,fmt,off,sz=gg.T[n]
    assert dims[0]==3072 and dims[1]>=512 and fmt=='Q8_0'
    m.append(gg.rows(n,0,512))
sys.stdout.buffer.write(np.stack(m,axis=1).tobytes())
PY
