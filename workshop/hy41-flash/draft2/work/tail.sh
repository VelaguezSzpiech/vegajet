#!/bin/bash
# tail.sh CASE ARMSUFFIX...   tail of the draft step from the reference hidden rows, real weights, under a minute each
I=/srv/ai/work/hy41-draft2-img; G=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; b=/srv/dev-bulk/builds/hy41/draft2/tp; C=${CASES:-/srv/dev-bulk/builds/hy41/draft/cases}; c=$1; shift
for x in "$@"; do [ $x = base ] && x=; timeout 300 /srv/dev/projects/hy41-flash/light.sh timeout 55 $b/realstep --img $I --part1 $G --case $C/$c.dfin --ref $C/$c.dfref --arm best6+s4+normf+normv+lines+hshare+headp+pickpar+r3$x --steps 1 --tail-only 2>&1; done
