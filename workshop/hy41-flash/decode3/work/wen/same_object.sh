#!/bin/bash
# same_object.sh   compiles the committed source once more and compares with the object of the tested engine; only then COMMIT names this commit
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/decode3/w-wen; O=/srv/dev-bulk/builds/hy41/decode3/engine_wide1; R=/srv/dev/projects/hy41-flash; set -e; git -C $S diff --quiet HEAD
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O2 -w $I -DVJ_DECODE_CODE=\"$(python3 -B $R/prefill/work/decode_stamp.py $S)\" -c $S/tools/hy41_prefill_engine.cpp -o $O/again.o
cmp $O/again.o $O/obj/hy41_prefill_engine.o && cmp $S/ops/kernels/hsaco_gates.txt <(git -C $S show HEAD:ops/kernels/hsaco_gates.txt) && git -C $S rev-parse HEAD > $O/COMMIT && echo "SAME OBJECT, commit $(git -C $S rev-parse --short HEAD)"; rm -f $O/again.o
