#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clmega/work; W=$PWD; export TMPDIR=$W/tmp
./start39.sh; echo "build rc=$?"
cd ../src; for t in test_kfd_queue_startup test_kfd_vram_aql_ring_cpu; do
 g++ -std=c++17 -O1 -UNDEBUG -ffunction-sections -fdata-sections -I. -I$W/gbuild/generated -I/usr/include/libdrm tests/$t.cpp core/kfd_runtime.cpp core/hsaco_bundle.cpp -Wl,--gc-sections,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=open -lpthread -ldl -o $W/t/$t 2>$W/t/$t.err || { echo "BUILD FAIL $t"; grep -m3 "error\|undefined" $W/t/$t.err; }
 $W/t/$t > $W/t/$t.log 2>&1; echo "$t rc=$?"; tail -2 $W/t/$t.log; done
g++ -std=c++17 -O1 -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/test_start_test.cpp -o $W/t/startmock && $W/t/startmock 2>/dev/null; echo "start mock rc=$?"
cd $W; OPTS="none 0x5f597ffe 0x5f5b5ffe 0x8035f5b5ffe" ./cpu_tests.sh; echo "tests rc=$?"
