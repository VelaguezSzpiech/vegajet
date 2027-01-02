#!/bin/bash
# wait5.sh NAME  ends when run NAME has ended (CARD-LOG line) or its script is gone
for i in $(seq 700); do awk -F'\t' -v n=$1 '$2=="draft2"&&$3==n{f=1}END{exit !f}' /srv/dev/projects/hy41-flash/CARD-LOG.tsv && break; pgrep -f "spec1h-run.sh $1|card.sh.* $1 " >/dev/null || break; sleep 5; done
grep -E "draft2.$1" /srv/dev/projects/hy41-flash/CARD-LOG.tsv | cut -c1-300
