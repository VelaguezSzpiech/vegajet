#!/bin/bash
# replay21.sh   whole program on the stand-in: the three arms of the card run with --check-ahead; text ends of way 31; planted ends; two lists that miss a kind (must fail)
cd "$(dirname "$0")"; O=/srv/dev-bulk/builds/hy41/prefill/engine_v21; mkdir -p rp; sha256sum < $O/SHA256SUMS.engine | cut -c1-64 > rp/BUILD; export RS=rs-replay PAUSE=0 ARMTOK=1920 ENDTOK=8
one() { local n=$1 d=$2; DRY= REPLAYS="$d" ./engine21.sh replay > rp/$n.log 2>&1; }
PROMPTS="1 5 63 64 65 127 128 129 200 640 1920 2040" one read '64 read'      # the release as it is used
PROMPTS="5 200 1920" one same8 '64 read --same8'; PROMPTS="5 200 1920" one exact64 '64 read --exact64'
one arms1920 '64 arms --arm-list exact64,rows128,rows128all'
ARMTOK=384 one arms '64 arms --arm-list exact64,rows128,rows128all --check-ahead'
ENDS=129,130,131,159,161,191,192,193,225,255,1183,1793,1889 one endsa '64 ends --rows128all'; ENDS=1154,1155,1185,1215,1216,1217,1279 one endsb '64 ends --rows128all'
ENDS=$(cat endslist) one endscard '64 ends --rows128all --ends-also rows128'
ENDS=129,130,131,192,193 one plant '64 ends --rows128all --plant-ends'; ENDS=192,193 one cover0 '64 ends --rows128all'; ENDS=129,192 one cover1 '64 ends --rows128all'
for n in arms arms1920 endscard endsa endsb plant cover0 cover1; do echo "== $n $(grep '^rc=' rp/$n.log)"; grep -E "^ENDS (COVER|BEHIND)|^ROWS128 RAN|FATAL|DIFFER" rp/$n.log | cut -c1-200; done
