#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clrace5/work; while systemctl --user is-active -q clrace5-cpu2; do sleep 3; done
./build.sh r3 2>&1 | grep -v "I/O error"; ./mkmod.sh m2; ln -sfn $PWD/mod/m2 b/r3/mod; cat b/r3/commit; stat -c 'diff %s' b/r3/diff
OPTS="none 0x5f597ffe 0xe00005f597ffe 0x1f5b5ffe" ./cpu_tests.sh; export BUILD=r3; ./ends1.sh --cpu 16 2>&1 | tail -15; ./ends1.sh --cpu 1200 2>&1 | tail -4; echo CPU3 END
