#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clmega/work
./bg-r33.sh && OPTS="none 0x1ffffff 0x1c00000 0x40000000 0xdf597ffe" taskset -c 0-8,12-20 ./cpu_tests.sh
echo DONE
