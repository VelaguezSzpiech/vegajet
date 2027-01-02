#!/bin/bash
# climb9-all.sh   stand-in, then the load on the CPU: plain (slides 66 and 5), card memory full of junk, junk with one clearing launch not counted
cd /srv/dev/projects/hy41-flash/draft2/work; rm -f climb9-*.log; ../../heavy.sh bash climb9-stand.sh || exit 1
bash climb9-replay.sh plain > /dev/null; K=5 bash climb9-replay.sh plain5 > /dev/null; JUNK=1 bash climb9-replay.sh junk > /dev/null; JUNK=1 SKIP_FILL=20 bash climb9-replay.sh skip > /dev/null
for f in plain plain5 junk skip; do echo "$f $(tail -1 climb9-$f.log) $(grep -a 'address check: [0-9]* launches' climb9-$f.log)"; done; echo REPLAYS DONE
