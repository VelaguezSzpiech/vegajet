#!/bin/bash
# replay29.sh   the ends load with way 29 alone, on the stand-in
cd "$(dirname "$0")"; export RS=rs-replay29 PAUSE=0 ARMTOK=1920 ENDTOK=8 ENDS=$(cat endslist); DRY= REPLAYS='64 ends --rows128' ./engine31.sh replay > rp/ends29.log 2>&1; grep -E "^rc=|^ENDS (COVER|BEHIND)|^ENDS:" rp/ends29.log
