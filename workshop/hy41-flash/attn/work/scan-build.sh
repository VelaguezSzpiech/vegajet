#!/bin/bash
# scan-build.sh: kernel, probe (device module) of src-scan (through ../../light.sh, in the background); result in scan-build.log
cd /srv/dev/projects/hy41-flash/attn/work; export SRC=$PWD/../src-scan
./build.sh stripe_index && ./scan.sh build && echo BUILT || echo "BUILD FAILED"
