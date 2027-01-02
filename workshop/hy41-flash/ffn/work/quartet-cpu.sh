#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/quartet
export TMPDIR=$O OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
F='-std=c++20 -O2 -I. -w -DHY41_EMU'
g++ $F -DVJ_HY_SITE4 -DVJ_HY_QUARTET -x c++ -c ops/kernels/vj_hy41_site.hip -o $O/quartet.o
g++ $F -DVJ_HY_SITE4 -x c++ -c ops/kernels/vj_hy41_site.hip -o $O/site4.o
g++ $F -DHY41_TEST_QUARTET tests/test_hy41_site4.cpp $O/site4.o $O/quartet.o -o $O/test
