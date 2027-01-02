#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/prefold
export TMPDIR=$O OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
F='-std=c++20 -O2 -I. -w -DHY41_EMU'
for n in 8 12 24; do
 f=1; if [[ $n == 12 ]]; then f=3; fi
 g++ $F -DVJ_HY_FMTS=$f -DVJ_HY_NB=$n -DVJ_HY_NAME=vj_hy41_q8_row1_nb$n -x c++ -c ops/kernels/vj_hy41_q8_row1.hip -o $O/q$n.o
done
g++ $F tests/test_hy41_prefold_width.cpp $O/{8,12,24,q8,q12,q24}.o -o $O/width
nice -n 19 ionice -c3 python3 -IB - <<'PY' | nice -n 19 ionice -c3 $O/width
import sys
sys.path.insert(0,'../../math/work')
import gg
from pathlib import Path
assert (Path(gg.P).parent / 'VERIFIED-PART1').is_file()
_,fmt,off,sz=gg.T['blk.30.attn_output.weight']
n=3072*22*272
assert fmt=='Q8_0' and sz>=n
sys.stdout.buffer.write(gg.read(off,n))
PY
