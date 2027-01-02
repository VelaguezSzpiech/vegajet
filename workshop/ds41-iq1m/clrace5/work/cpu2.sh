#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clrace5/work; while systemctl --user is-active -q clrace5-build3; do sleep 3; done
ln -sfn $PWD/mod/m1 b/r2/mod; cat b/r2/commit; stat -c 'diff %s' b/r2/diff
OPTS="none 0x5f597ffe 0xe00005f597ffe" ./cpu_tests.sh; ./ends1.sh --cpu 16 2>&1 | tail -15; ./ends1.sh --cpu 1200 2>&1 | tail -4; echo CPU2 END
