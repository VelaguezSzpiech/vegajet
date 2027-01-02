#!/bin/bash
# addr_last.sh   Every case of the address proof once, one after the other.
cd /srv/dev/projects/hy41-flash/split/work
bash addr.sh split 1,2; bash addr.sh site; for l in 1 2; do HY41_POS=1023 bash addr.sh split $l; done; HY41_POS=2047 bash addr.sh split 1; echo all done
