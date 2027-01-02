#!/bin/bash
# read-only DeepSeek lane: run.sh NAME
A=/srv/dev/projects/vegajet-audit-20261228; n=$1; cat $A/briefs/COMMON.txt $A/briefs/$n.txt > $A/logs/$n.prompt
env HOME=$HOME XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
 timeout 2400 vibe --auto-approve --enabled-tools read_file --enabled-tools grep --enabled-tools glob --enabled-tools ls \
 --workdir /srv/dev/projects --prompt-file $A/logs/$n.prompt </dev/null > $A/reports/$n.md 2> $A/logs/$n.err
echo "$n rc=$? words=$(wc -w < $A/reports/$n.md)"
