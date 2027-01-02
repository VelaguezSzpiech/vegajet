#!/bin/bash
# replay32.sh   whole program on the stand-in: arms of the card run (1920 positions, and 384 with --check-ahead), the three loads of text ends, planted ends, and a load that misses kinds (must fail)
cd "$(dirname "$0")"; O=/srv/dev-bulk/builds/hy41/split10/be32; mkdir -p rp; sha256sum < $O/SHA256SUMS.engine | cut -c1-64 > rp/BUILD; export RS=rs-replay PAUSE=0 ARMTOK=1920 ENDTOK=8
one() { local n=$1 d=$2; DRY= REPLAYS="$d" ./engine32.sh replay > rp/$n.log 2>&1; }
one arms1920 '64 arms --arm-list exact64,rows128all,rows256'; ARMTOK=384 one arms '64 arms --arm-list exact64,rows128all,rows256 --check-ahead'
for x in A B C; do ENDS=$(cat ends$x) one ends$x '64 ends --rows256'; done
ENDS=257,258,259 one plant '64 ends --rows256 --plant-ends'; ENDS=257 one cover '64 ends --rows256'
for n in arms1920 arms endsA endsB endsC plant cover; do echo "== $n $(grep '^rc=' rp/$n.log)"; grep -E "^ENDS (COVER|BEHIND|ORDER)|RAN .*never|^ROOM|FATAL|DIFFER" rp/$n.log | cut -c1-200; done
