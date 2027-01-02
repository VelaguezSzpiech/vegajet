#!/bin/bash
set -e; cd /srv/dev/projects/hy41-flash/core/src; O=/srv/dev-bulk/builds/hy41/core; X=$O/startup-test; mkdir -p $X; export TMPDIR=$O
F="-std=c++20 --param ggc-min-expand=15 --param ggc-min-heapsize=180000 -O1 -UNDEBUG -Wall -Wextra -ffunction-sections -fdata-sections -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm $SAN"
g++ $F -c core/kfd_runtime.cpp -o $X/rt.o; g++ $F -c core/hsaco_bundle.cpp -o $X/hb.o; g++ $F -c tests/test_kfd_queue_startup.cpp -o $X/t.o
g++ $SAN $X/t.o $X/rt.o $X/hb.o -Wl,--gc-sections,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=open -lpthread -o $X/t; timeout 30 $X/t 2>$X/err.txt; echo "test rc=$?"
