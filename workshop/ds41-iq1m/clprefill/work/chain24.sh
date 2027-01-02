#!/bin/bash
# after clmega's mega12-p1200: the two checks of the merge commit; retries only when the queue rules say "later"
cd "$(dirname "$0")"
until awk -F'\t' '$2=="clmega" && $3=="mega12-p1200" && $5!="rc=queue"{f=1} END{exit !f}' ../../CARD-LOG.tsv; do sleep 10; done
one() { for i in $(seq 120); do bash merged.sh $1 $2 > $2.out 2>&1; rc=$?; grep -qE "goes first|try later|already has|the real model needs|only .* GiB|MemAvailable" $2.out || break; sleep 25; done; echo "$2 rc=$rc $(tail -1 $2.out | cut -c1-200)"; return $rc; }
one tile mtile24 && one step1200 mstep24
