#!/bin/bash
# build8.sh   engine with copied drafts from w2 into eng8
D=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2; cd $B/w2
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$B/eng8 $D/heavy.sh timeout 1200 tools/hy41_build.sh gates engine > $D/draft2/work/build8.log 2>&1; r=$?; echo "rc $r"; grep -E "error" $D/draft2/work/build8.log | head; ls -la --time-style=+%T $B/eng8/hy41_engine; exit $r
