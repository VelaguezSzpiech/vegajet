#!/bin/bash
# evalrun.sh NAME ARGS...   dfly_eval on the three texts -> ev/NAME_{tool,en,code}.npz, log ev/NAME.log
B=/srv/dev-bulk/builds/hy41/draft2; n=$1; shift; mkdir -p $B/ev
for t in ${TEXTS:-tool en code}; do timeout 900 /srv/dev/projects/hy41-flash/light.sh /srv/dev/opt/faster-whisper/bin/python3 -B /srv/dev/projects/hy41-flash/draft2/work/dfly_eval.py $B/dump/draft_$t $B/ev/${n}_$t.npz "$@"; done > $B/ev/$n.log 2>&1
grep accepted $B/ev/$n.log || tail -3 $B/ev/$n.log
