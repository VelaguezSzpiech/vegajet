#!/bin/bash
# b.sh SRC OUT FLAGS
cd /srv/dev/projects/ds41-iq1m/clrace8/work/tab; export TMPDIR=$PWD/../tmp ROCM_PATH=/opt/rocm-6.4.1; S=../../src
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n19 taskset -c 0-8,12-20 /opt/rocm-6.4.1/bin/hipcc -x hip --offload-arch=gfx906 -O3 -std=c++17 -I$S -I$S/include -save-temps=obj ${@:3} -o $2 $1 2>&1 | grep -E "error|warning: .*(spill|unroll)" ; ls -la $2
