#!/bin/sh
# eng.sh OUT: the engine alone
cd /srv/dev-bulk/builds/m5n/batch2/src; rocm=/srv/dev/opt/therock-7.12
nice -n 19 $rocm/lib/llvm/bin/clang++ -O2 -std=c++20 -Wall -I. -Iops/kernels/m5n -I$rocm/include tools/m5n/vj_m5n_engine.cpp core/gguf_reader.cpp -o $1/vj_m5n_engine -L$rocm/lib -lhsa-runtime64 -pthread -Wl,-rpath,$rocm/lib
