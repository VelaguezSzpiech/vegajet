#!/bin/bash
# build7.sh   drafted engine from w2 into eng7
D=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2; cd $B/w2
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$B/eng7 $D/heavy.sh timeout 590 tools/hy41_build.sh gates engine > $D/draft2/work/build7.log 2>&1; r=$?; echo "rc $r"; grep -E "error" $D/draft2/work/build7.log | head; ls -la --time-style=+%T $B/eng7/hy41_engine; exit $r
