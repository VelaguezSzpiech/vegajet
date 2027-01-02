#!/bin/bash
# all CPU: build both programs against their stand-ins, one switched prompt in each, compare the prefill launches
cd /srv/dev/projects/hy41-flash/prefill/work; M=/srv/dev-bulk/builds/hy41/prefill/merged; ./merged_release.sh build || exit 1; ./merged_build.sh prompt merged || exit 1
./merged_release.sh replay 256 $M/rel256.log; LAUNCH_RAW=$M/tmp/mer ./merged_replay.sh $M/r3.log sw:256; grep -E '^(PROMPT|MEASURED PROMPT|HASH|rc=)|FATAL|CHECK launches|CHECK kernels|outside|refused' $M/r3.log $M/rel256.log | cut -d/ -f8- | cut -c1-260; python3 -I pre_lists_cmp.py $M/tmp/mer $M/tmp/rel
