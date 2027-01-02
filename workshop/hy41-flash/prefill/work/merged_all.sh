#!/bin/bash
# merged_all.sh   CPU only: build both programs against their stand-ins; rooms of the three sets; one switched prompt against the release engine
cd /srv/dev/projects/hy41-flash/prefill/work; M=/srv/dev-bulk/builds/hy41/prefill/merged; V=/srv/dev-bulk/builds/hy41/prefill/order
./merged_release.sh build || exit 1; ./merged_build.sh prompt merged prompt_p merged_p || exit 1; ls -la $V/merged_replay $V/merged_plants $M/release_replay | cut -c24-
for s in raw climb81; do PROG=$V/merged_plants OUT=$M/tmp/count INDEX=$M/index.txt ROOM_COUNT=1 MORE="--prompt-mod $M/pmod --prompt-limit 100000" timeout 900 ../../heavy.sh bash set_replay.sh count $s > $M/count.$s.log 2>&1; echo "== room $s"; grep -E 'bytes behind|FATAL|^rc=' $M/count.$s.log | cut -c1-220; done
./merged_release.sh replay 256 $M/rel256.log; LAUNCH_RAW=$M/tmp/mer ./merged_replay.sh $M/r3.log sw:256; grep -hE '^(PROMPT|MEASURED PROMPT|HASH.*layer 41|HASH.*weights|rc=)|FATAL|CHECK launches|CHECK kernels|outside|refused' $M/r3.log $M/rel256.log | cut -c1-260; python3 -I pre_lists_cmp.py $M/tmp/mer $M/tmp/rel
