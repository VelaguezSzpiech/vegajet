#!/bin/bash
# row1.sh VARIANT...   measures step/b2/VARIANT on one card
cd /srv/dev/projects/ds41-iq1m; P=$PWD/main/work/step/b2
for v in "$@"; do n=row1-$v-$(date +%H%M%S); VJ_LANE=main ./card.sh -c ${C:-1} -t 90 $n -- env VJ_ROW1_ONLY=1 $P/probe --gpu $P/$v >/dev/null 2>&1; echo "== $v rc $?"; grep -aE 'row1|FAIL|rror' main/work/cards/$n.log | cut -c1-140; done
