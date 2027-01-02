#!/bin/bash
# build10.sh   engine with copied drafts from w2 into eng10
D=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2; cd $B/w2
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$B/eng10 $D/heavy.sh timeout 1200 tools/hy41_build.sh gates engine > $D/draft2/work/build10.log 2>&1; r=$?; echo "rc $r"; grep -E "error" $D/draft2/work/build10.log | head; ls -la --time-style=+%T $B/eng10/hy41_engine; exit $r
