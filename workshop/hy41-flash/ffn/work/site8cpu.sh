#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/site8 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/site8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
F='-std=c++20 -O2 -I. -w -DHY41_EMU'
g++ $F -x c++ -c ops/kernels/vj_hy41_site.hip -o $O/site.o
g++ $F -DVJ_HY_SITE4 -x c++ -c ops/kernels/vj_hy41_site.hip -o $O/site4.o
g++ $F tests/test_hy41_site4.cpp $O/site.o $O/site4.o -o $O/test
nice -n 19 ionice -c3 python3 -IB - <<'PY' | $O/test
import sys
sys.path.insert(0,'../../math/work')
import gg
for name in ('hc_ffn_fn','hc_ffn_scale','hc_ffn_base','post_attention_norm','ffn_norm'):
 dims,fmt,off,sz=gg.T['blk.30.'+name+'.weight']
 assert fmt=='F32'
 sys.stdout.buffer.write(gg.read(off,sz))
PY
