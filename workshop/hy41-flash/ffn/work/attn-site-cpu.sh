#!/bin/bash
set -euo pipefail
export B=/srv/dev-bulk/builds/hy41/ffn/attn-site
export TMPDIR=$B OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EMU=1 bash ../work/attn-site.sh 10 11 21 22
g++ -std=c++20 -O2 -I. -w -DHY41_EMU -DHY41_TEST_ATTN_SITE tests/test_hy41_site4.cpp $B/{10,11,21,22}.o $B/../prefold/{q12,q24}.o $B/../round11/emu/{site,site4}.o -o $B/test
nice -n 19 ionice -c3 python3 -IB tools/hy41_site4_real.py $B/test ../../math/work attn-site
