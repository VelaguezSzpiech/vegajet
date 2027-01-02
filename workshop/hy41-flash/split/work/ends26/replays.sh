#!/bin/bash
# replays.sh   text ends in partly filled batches at 64 + N, 128 + N and 1856 + N, N 0 to 63, for bundle and attsmall, eight runs, two at a time; then the list for the cards, a planted bit in logits, caches and tokens,
# and the old short list, which must fail for want of cover; all ways on same8 in turns, and the default way. rc 5 on purpose: the stand-in returns zeros. Logs rp/NAME.log
cd /srv/dev/projects/hy41-flash/split/work/ends26; rm -rf rp; mkdir -p rp; sha256sum /srv/dev-bulk/builds/hy41/split10/be2/SHA256SUMS.engine > rp/BUILD
run() { RS=rs-$1 ARMTOK=$2 PAUSE=0 ENDS=$3 ENDTOK=$4 REPLAYS="64 ends --bundle --ends-also attsmall ${5:-}" ./engine26.sh replay > rp/$1.log 2>&1; }
all() { local a; for a in "$@"; do run all-$a 1920 $a:$((a+7)),$((128+a)):$((135+a)),$((1856+a)):$((1863+a)) 2; done; }
(all 0 8 16 24; run plant 1920 1,2,3,129,1857 2 --plant-ends) & (run card 1920 $(cat cardlist) 8; run short 384 1,2,33,63 2; RS=rs-ways ARMTOK=384 PAUSE=0 REPLAYS="64 arms --arm-list exact64,same8,same8small,attend,attsmall,bundle --check-ahead" ./engine26.sh replay > rp/ways.log 2>&1; RS=rs-def ARMTOK=384 PAUSE=0 ENDS=1,33 ENDTOK=2 REPLAYS="64 ends " ./engine26.sh replay > rp/default.log 2>&1; all 32 40 48 56) & wait; echo ALLDONE > rp/DONE
