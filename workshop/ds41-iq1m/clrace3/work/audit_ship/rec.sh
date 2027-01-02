#!/bin/bash
# rec.sh TREE BUILD OUT [TESTFILE]: launch recorder of one tree from its own objects
B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; export TMPDIR=$B/tmp; S=$B/$1 D=$B/$2 T=${4:-$B/$1/tests/test_iq_long_chain.cpp}; cd $S
I="-I$D/g/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
g++ -std=c++17 -O1 -fopenmp -fno-access-control $I -c $T -o $B/chk/$3.o 2>$B/chk/$3.err || { grep -m5 error $B/chk/$3.err; exit 1; }
rm -f $B/chk/$3.a; ar rcs $B/chk/$3.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill\|kfd_backend")
g++ -fopenmp $B/chk/$3.o $D/obj/ds41_iq1m_kfd_backend.o $B/chk/$3.a -lpthread -ldl -o $B/chk/$3 2>&1 | grep -m5 -E "undefined|error"; ls -la $B/chk/$3
