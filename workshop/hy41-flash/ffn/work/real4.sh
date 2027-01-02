#!/bin/bash
# From src under light.sh. Two guarded runs with real layer 30 router + bias, no weight dumps.
set -euo pipefail
export OUT=/srv/dev-bulk/builds/hy41/ffn/next/rank RANK8=1 ONLY=test OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools/hy41_ffn_build.sh emu
for edge in '' a; do
  nice -n 19 ionice -c3 python3 -IB - <<'PY' | "$OUT/ffn_emu" 98 $edge
import sys
sys.path.insert(0,'../../math/work')
import gg
for name in ('ffn_gate_inp.weight','exp_probs_b.bias'):
    n='blk.30.'+name
    dims,fmt,off,sz=gg.T[n]
    assert fmt=='F32' and sz==(512*3072*4 if name.endswith('weight') else 512*4)
    sys.stdout.buffer.write(gg.read(off,sz))
PY
done
