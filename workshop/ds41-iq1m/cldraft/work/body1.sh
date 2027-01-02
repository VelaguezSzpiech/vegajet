#!/bin/bash
# Tp3Body on the cards against the CPU-checked body outputs, code then prose (no target model, little RAM)
D=/srv/dev/projects/ds41-iq1m; cd $D/dspark; rc=0
for x in code1 prose1; do echo "== $x"; ./work/body_card /srv/ai/work/ds41-1214-dspark-q3 $D/dspark/work/tp3_hs $D/iq1s/work/dbench/in_$x $D/iq1s/work/caps/$x.cap || rc=1; done; exit $rc
