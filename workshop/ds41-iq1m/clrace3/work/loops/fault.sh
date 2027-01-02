#!/bin/bash
# fault.sh : only the last part of build.sh (planted fault: the first word is not printed)
set -e; L=$(dirname "$(realpath "$0")"); Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/words; D=$Z/words1; export TMPDIR=$Z/tmp; cd $S; G="nice -n19 taskset -c 0-8,12-20 g++ -std=c++17"
eval "$(sed -n '/^O=\$(ls/,/^t(){/p' $L/build.sh)"; eval "$(sed -n '/^m=/,/^for f in tools/p' $L/build.sh)"
