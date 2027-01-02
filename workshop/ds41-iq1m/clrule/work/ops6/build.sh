#!/bin/bash
cd "$(dirname "$0")"; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -19 taskset -c 0-8,12-20 /usr/bin/hipcc -O3 -Wno-unused-result --offload-arch=gfx906 ../../src/tools/irongate/ops6.cpp -o ops6
