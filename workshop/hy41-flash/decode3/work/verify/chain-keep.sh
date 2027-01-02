#!/bin/bash
# chain-keep.sh   build the engine of w-early, then replay: @keep and @ring5 alone and together (every pass compared with merged lists), all positions and all tags (VJ_HY41_PATCH_CHECK=2)
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep; . ./arms.sh; B="$S@first8"; B="${B/8hs/8hsjk}"; export MODINDEX=$PWD/index.txt
../../../heavy.sh bash ebuild.sh > ../verify/keep-build.log 2>&1 || { echo "BUILD FAILED"; tail -5 ../verify/keep-build.log; exit 1; }
VJ_HY41_PATCH_CHECK=${CHECK:-1} STEPS=${STEPS:-300} ./replay.sh keep1 "$P,${B/@copy/},${B/@copy/}@keep,${B/@copy/}@ring5,$B@keep@ring5" > /dev/null 2>&1
grep -aE "PROOF|NOTE @keep|FATAL|address check|CHECK early|MEASURED EARLY|MEASURED VERIFY|^rc=|FAIL" replay-keep1.log | cut -c1-330; echo "EXACT lines $(grep -ac '^EXACT' replay-keep1.log)"
