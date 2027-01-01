#!/bin/bash
# real.sh ARM NAME   whole draft step with real Q8 weights on the CPU, two positions; must give the reference tokens and the hash of the base arm
b=/srv/dev-bulk/builds/hy41/draft; for c in short long; do timeout 1500 ${RUN:-../../../light.sh} timeout 1200 /srv/dev-bulk/builds/hy41/decode3/dsite/realstep --img /srv/ai/work/hy41-draft-img-q8 --part1 /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --case $b/cases/$c.dfin --ref $b/cases-q8/$c-q8.dfref --arm $1 > real-$c-$2.log 2>&1; echo "$c $2 rc=$?"; grep REALSTEP real-$c-$2.log; done
