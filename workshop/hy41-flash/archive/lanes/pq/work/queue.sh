#!/bin/bash
# queue.sh : runs the commands of the files work/q/*.cmd one after another (one simulation per lane at a time)
cd /srv/dev/projects/hy41-flash/pq/work; mkdir -p q done
exec 8>.queue.lock; flock -n 8 || exit 0
while :; do f=$(ls q/*.cmd 2>/dev/null | head -1); [ -n "$f" ] || { sleep 3; continue; }; mv $f done/; bash done/$(basename $f) 8>&-; done
