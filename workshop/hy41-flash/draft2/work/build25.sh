#!/bin/bash
# build25.sh   engine with copied drafts from w5 into eng25
D=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2; cd $B/w5
sed -i "s#/srv/dev-bulk/builds/hy41/draft2/eng24#/srv/dev-bulk/builds/hy41/draft2/eng25#g; s#draft2/w5#draft2/w5#g" $B/eng25/cmake/CMakeCache.txt
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"
OUT=$B/eng25 $D/heavy.sh timeout 1200 tools/hy41_build.sh gates engine > $D/draft2/work/build25.log 2>&1; r=$?; echo "rc $r"; grep -E "error" $D/draft2/work/build25.log | head; ls -la --time-style=+%T $B/eng25/hy41_engine; [ $r = 0 ] && bash /srv/dev/projects/hy41-flash/draft2/work/gate25.sh
