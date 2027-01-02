#!/bin/bash
# the tests that the restart cut off
cd "$(dirname "$0")/../src"; export TMPDIR=$PWD/../work/tmp
sed 's/^for t in .*do$/for t in prefill_m6 index_m6 csa_m6 head_row1 gu_row1_q1 bf16_m6 dense_m6 dense_row1 ; do/; s#cd /srv.*src;#cd /srv/dev/projects/ds41-iq1m/clmega/src;#' ../work/cpu_tests.sh > ../work/tmp/ct.sh
OPTS="none 0x1ffffff 0x1f597ffe 0x5f597ffe 0xdf597ffe 0x5f5b5ffe" taskset -c 0-8,12-20 bash ../work/tmp/ct.sh
