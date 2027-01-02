#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp/hip
touch tmp/hip/hip_{runtime,fp16}.h
exec 9>tmp/compile.0
flock 9
bash build.sh vj_mla_flash_prefill vj_prefill_gemm_q8
python3 verify.py
nice -n15 g++ -std=c++20 -O2 -Wno-attributes -Itmp -I../repo/ops/kernels oracle.cpp -o oracle
nice -n15 ./oracle >oracle.log
tail -5 oracle.log
nice -n15 g++ -std=c++17 -fopenmp -fsyntax-only -I../repo/build-gpu/generated -I../repo -I../repo/include -I../repo/core core/vm_engine.cpp
awk '/^bool bar0_guard\(/{f=1} f; f&&/^}/{exit}' core/vm_engine.cpp >tmp/guard.inc
awk '/The MoE ran once/{f=1} f; f&&/split && !flush/{exit}' core/vm_engine.cpp >tmp/stage.inc
nice -n15 g++ -std=c++17 -O2 -Itmp -I../repo ar_test.cpp -o ar_test
nice -n15 ./ar_test | tee ar.log
for f in ops/kernels/*.hip; do diff -u --label a/$f --label b/$f ../repo/$f $f || test $? = 1; done > kernels.patch
f=core/vm_engine.cpp
diff -u --label a/$f --label b/$f ../w72_pi_prefill_m256/work/$f $f > ar512_after_w72.patch || test $? = 1
git -C ../repo apply --check "$PWD/kernels.patch"
git -C ../repo apply --check "$PWD/ar512_after_w72.patch"
(cd ../repo && bash tools/privacy_audit.sh) | tee privacy.log
awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -
