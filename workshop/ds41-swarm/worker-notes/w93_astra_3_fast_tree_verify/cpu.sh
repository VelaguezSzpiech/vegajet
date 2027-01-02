#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
for t in "$@"; do
 nice -n15 clang++ -std=c++17 -I. -Iinclude -Itmp/generated -ffp-contract=off -pthread -O1 tests/test_ds41_$t.cpp tmp/{vm_engine,ds41_dispatch_hot}.o -Wl,--start-group tmp/lib*.a -Wl,--end-group -lgomp -ldl -o tmp/$t
 if [ "$t" != dspark_e2e ]; then nice -n15 tmp/$t; fi
done
