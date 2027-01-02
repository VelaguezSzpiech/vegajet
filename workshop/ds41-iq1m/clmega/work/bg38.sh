#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clmega/work; W=$PWD
taskset -c 0-8,12-20 nice -n19 ./build.sh r38 > b38.log 2>&1; echo "build rc=$?" >> b38.log
mkdir -p gatebin38; cp gbuild/vj_hsaco_gate gatebin38/
SRC=$W/../src GATEBIN=$W/gatebin38 taskset -c 0-8,12-20 nice -n19 python3 buildmod.py m16 > mod16.log 2>&1; echo "mod rc=$?" >> mod16.log
OPTS="none 0x5f597ffe 0x4005f597ffe 0x5f5b5ffe 0x8035f5b5ffe" taskset -c 0-8,12-20 nice -n19 ./cpu_tests.sh > ct38.log 2>&1; echo "tests rc=$?" >> ct38.log
