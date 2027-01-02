#!/bin/bash
# waits for the build of eng2, then the cleared run rows2
cd "$(dirname "$(readlink -f "$0")")"; E=/srv/dev-bulk/builds/hy41/draft2/eng2
while pgrep -f "hy41_build.sh gates engine" >/dev/null; do sleep 5; done
[ -x $E/hy41_engine ] && ! grep -qE "error|Killed" build-eng2.log || { echo "build failed"; exit 1; }
./rows2-run.sh rows2 > rows2-submit.log 2>&1; echo "rc $?" >> rows2-submit.log
