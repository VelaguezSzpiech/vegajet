#!/bin/bash
# lane-start.sh ENGINE LANE   Starts one lane (astra | ds | neon) as a user unit; does nothing if any unit of this lane runs.
R=/srv/dev/projects/hy41-flash; e=$1; l=$2; [ -x $R/$e-lane.sh ] && [ -d $R/$l/src ] || exit 2
for x in astra lane neon; do systemctl --user -q is-active hy41-$x-$l && exit 0; done
u=$e; [ $e = ds ] && u=lane; rm -f $R/$l/work/STATUS
systemd-run --user --collect -q --unit=hy41-$u-$l -p MemoryMax=1G -p OOMPolicy=continue -p "CPUAffinity=0-8 12-20" -E P=openai-codex -E PI_CODEX_FAST=1 nice -n 10 $R/$e-lane.sh $l && echo "$(date +%T) started $e $l"
