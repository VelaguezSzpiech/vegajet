#!/bin/bash
# build15.sh   engine with copied drafts from w5 into eng15
D=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2; cd $B/w5
sed -i "s#/eng14/#/eng15/#g; s#/eng14\$#/eng15#" $B/eng15/cmake/CMakeCache.txt
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$B/eng15 $D/heavy.sh timeout 1200 tools/hy41_build.sh gates engine > $D/draft2/work/build15.log 2>&1; r=$?; echo "rc $r"; grep -E "error" $D/draft2/work/build15.log | head; ls -la --time-style=+%T $B/eng15/hy41_engine; [ $r = 0 ] && bash /srv/dev/projects/hy41-flash/draft2/work/gate15.sh
