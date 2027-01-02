#!/bin/bash
# junk/run.sh NAME BINARY PLANT "MODE ARGS"   one replay with junk memory; log junk/NAME.log
cd "$(dirname "$0")/.."; export SLIDE0=${SL:-600}; J=/srv/dev-bulk/builds/hy41/plain/engine_v21t/junk; export RS=rs-junk-$1 PAUSE=0 ENDTOK=8 ENDFILE=/srv/dev/projects/hy41-flash/plain/work/v21/prompts/p2049.i32 ENDS=$(cat endslist) VJ_REPLAY_KERNELS=1 JUNK_PLANT=$3
DRY= RP=$J/$2 REPLAYS="$4" ./engine21.sh replay > junk/$1.log 2>&1; echo "$1: $(grep '^rc=' junk/$1.log) $(tail -n 5 junk/$1.log | grep '^JUNK CHECK')"
