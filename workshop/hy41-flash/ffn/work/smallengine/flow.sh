#!/bin/bash
# flow.sh build | ROWS TEXTROWS BATCHES LAYERS   whole prefill lists in the emulator (real kernels, made-up weights in the formats of the layers): wide experts and the products of same8, today's small launches against the new ones, every byte of caches, index rows, x of the head and last logits
S=/srv/dev-bulk/builds/hy41/ffn/small; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/ffn/flow; mkdir -p $O; cd $S; set -e
CC="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O2 -g0 -DHY41_EMU_THREADS=6 -mf16c -mavx2 -w -Itests/hy41_emu -I. -Iops/kernels"
if [ "$1" = build ]; then $R/heavy.sh timeout 590 $CC -c tests/test_hy41_prefill_flow.cpp -o $O/flow.o; $R/heavy.sh timeout 590 $CC -c tests/hy41_step_emu_tu.cpp -o $O/step.o; $R/light.sh $CC -c tests/hy41_pq_values_emu_tu.cpp -o $O/values.o; $R/light.sh $CC $O/flow.o $O/step.o $O/values.o core/gguf_reader.cpp -o $O/flow -fuse-ld=lld -lpthread; echo built; exit; fi
N=$1 T=$2 K=$3 L=$4; for w in "" 1; do export WIDE=1 SAME8=1 REAL=$T FILLER=1 NOIDS=1 OUT=$O/w$w-$N-$L.bin; [ -n "$w" ] && export SMALL=1 || unset SMALL
  $R/heavy.sh timeout 590 $O/flow $L $N $K 0 $L $O/bulk 0 1 > $O/w$w-$N-$L.log 2>&1 || { echo "FAIL run $N $L small=$w"; tail -3 $O/w$w-$N-$L.log; exit 1; }; done
grep -q '^SMALL' $O/w1-$N-$L.log && grep -q '^SAME8' $O/w1-$N-$L.log || { echo "FAIL switch not on"; exit 1; }
cmp $O/w-$N-$L.bin $O/w1-$N-$L.bin && echo "PASS small = today, $N rows, $L layers, $T text rows in $K batches: $(stat -c %s $O/w-$N-$L.bin) bytes equal" || echo "FAIL $N $L"
