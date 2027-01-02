#!/bin/bash
# flow.sh build | run ARGS...   test_hy41_prefill_flow of the worktree (recipe of prefill/work/local.sh)
S=/srv/dev-bulk/builds/hy41/split9/pw; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; cd $S; set -e; export TMPDIR=$O; mkdir -p $O/bulk
CC="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O2 -g0 -DHY41_EMU_THREADS=4 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels"
if [ "$1" = build ]; then $R/heavy.sh timeout 900 $CC -c tests/test_hy41_prefill_flow.cpp -o $O/f.o; $R/heavy.sh timeout 900 $CC -c tests/hy41_step_emu_tu.cpp -o $O/f-step.o; $R/light.sh $CC -c tests/hy41_pq_values_emu_tu.cpp -o $O/f-values.o; $R/light.sh $CC $O/f.o $O/f-step.o $O/f-values.o core/gguf_reader.cpp -o $O/${F:-flow} -fuse-ld=lld -lpthread; echo built; exit; fi
shift; exec $R/${SLOT:-heavy.sh} timeout ${T:-7000} $O/${F:-flow} "$@"
