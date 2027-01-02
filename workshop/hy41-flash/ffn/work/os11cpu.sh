#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/round11 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/round11 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
F='-std=c++20 -O2 -I. -w -DHY41_EMU'
g++ $F -x c++ -c ops/kernels/vj_hy41_ffn_out_site.hip -o $O/os.o
g++ $F -DHY41_TEST_OUT_SITE tests/test_hy41_site4.cpp $O/emu/{site,site4,out}.o $O/os.o -o $O/os_test
nice -n 19 ionice -c3 python3 -IB - <<'PY' | $O/os_test
import sys
sys.path.insert(0,'../../math/work')
import gg
for l,name in [(30,'hc_attn_fn'),(30,'hc_attn_scale'),(30,'hc_attn_base'),(29,'post_ffw_norm'),(30,'attn_norm'),(29,'ffn_routed_up'),(29,'ffn_down_shexp')]:
 dims,fmt,off,sz=gg.T[f'blk.{l}.{name}.weight']
 assert fmt==('Q8_0' if name.startswith('ffn_') else 'F32')
 sys.stdout.buffer.write(gg.read(off,sz))
PY
