#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clmega/work
OPTS="none 0x5f597ffe 0x4005f597ffe 0x5f5b5ffe 0x8035f5b5ffe" taskset -c 0-8,12-20 nice -n19 ./cpu_tests.sh > ct38.tmp 2>&1; echo "tests rc=$?" >> ct38.tmp; mv ct38.tmp ct38.log
