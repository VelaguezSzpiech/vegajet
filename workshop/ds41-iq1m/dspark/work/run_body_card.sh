#!/bin/bash
set -e
cd /srv/dev/projects/ds41-iq1m/dspark
IN=/srv/dev/projects/ds41-iq1m/iq1s/work/dbench
CAPS=/srv/dev/projects/ds41-iq1m/iq1s/work/caps
./work/body_card /srv/ai/work/ds41-1214-dspark-q3 work/tp3_hs "$IN/in_code1" "$CAPS/code1.cap"
./work/body_card /srv/ai/work/ds41-1214-dspark-q3 work/tp3_hs "$IN/in_prose1" "$CAPS/prose1.cap"
