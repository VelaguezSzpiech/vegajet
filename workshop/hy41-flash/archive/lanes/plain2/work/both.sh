#!/bin/bash
cd /srv/dev/projects/hy41-flash/plain2/src; ../work/pm4test.sh >../work/pm4test.log 2>&1; echo "rc=$?" >>../work/pm4test.log; ../work/gap_build.sh >../work/gap_build.log 2>&1; echo "rc=$?" >>../work/gap_build.log
