#!/bin/bash
# replays22.sh   whole run at 1920 tokens with the three ways, then every text end from 0 to 63 (stand-in returns zeros: rc 5 on purpose there)
cd /srv/dev/projects/hy41-flash/split/work/attend; sha256sum /srv/dev-bulk/builds/hy41/split9/ae/SHA256SUMS.engine
ARMTOK=1920 PAUSE=0 REPLAYS=$'64 arms --arm-list exact64,same8,attend --check-ahead' ./engine22.sh replay
ARMTOK=384 PAUSE=0 ENDS=0:63 ENDTOK=2 REPLAYS=$'64 ends --attend' ./engine22.sh replay; echo ALLDONE
