#!/bin/bash
# merged_count.sh   test build, then the room of the sets raw and mix, read off
cd /srv/dev/projects/hy41-flash/prefill/work; M=/srv/dev-bulk/builds/hy41/prefill/merged; V=/srv/dev-bulk/builds/hy41/prefill/order; ./merged_build.sh merged_p prompt_p || exit 1
for s in raw mix; do PROG=$V/merged_plants OUT=$M/tmp/count INDEX=$M/index.txt ROOM_COUNT=1 MORE="--prompt-mod $M/pmod" timeout 900 ../../heavy.sh bash set_replay.sh count $s > $M/count.$s.log 2>&1; echo "== room $s"; grep -E 'bytes behind|FATAL|^rc=' $M/count.$s.log | cut -c1-220; done
