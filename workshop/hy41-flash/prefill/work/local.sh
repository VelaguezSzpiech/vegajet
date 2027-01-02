#!/bin/bash
# local.sh build | BATCH TEXTROWS [LAYERS]   layer-local check of the prefill in the emulator, real kernels, CPU only (environment: MODEL TEXT PICK BASE PLANTS, see tests/test_hy41_prefill_flow.cpp)
S=/srv/dev/projects/hy41-flash/prefill/src; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/local; cd $S; set -e; F=${OUT:-flow2}
CC="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O2 -g0 -DHY41_EMU_THREADS=6 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels"
if [ "$1" = build ]; then $R/heavy.sh timeout 900 $CC -c tests/test_hy41_prefill_flow.cpp -o $O/$F.o; $R/heavy.sh timeout 900 $CC -c tests/hy41_step_emu_tu.cpp -o $O/$F-step.o; $R/light.sh $CC -c tests/hy41_pq_values_emu_tu.cpp -o $O/$F-values.o; $R/light.sh $CC $O/$F.o $O/$F-step.o $O/$F-values.o core/gguf_reader.cpp -o $O/$F.new -fuse-ld=lld -lpthread; mv $O/$F.new $O/$F; echo built; exit; fi
L=${3:-42}; LOCAL=1 LONG=1 $R/heavy.sh timeout 7000 $O/$F $L $1 ${CHUNKS:-1} 0 $L $O/bulk 0 $2
