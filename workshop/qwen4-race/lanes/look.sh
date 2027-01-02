#!/bin/bash
# look.sh [MINUTES]: lanes, last trials, queue and every card result of the last minutes
cd /srv/dev/projects/qwen4-race/lanes; ./checkin.sh | grep -E '^==|queue|free|load|^[0-9]{2}:[0-9]{2}$'
for l in attn draft moe mix xchg; do echo "-- $l: $(git -C $l/src log --oneline -1) | ahead $(git -C $l/src rev-list --count qwen4/swarm-attn..HEAD) | $(tail -1 $l/work/rounds.log)"; tail -n2 $l/work/CLIMB.tsv | cut -c1-330; done
pgrep -af 'flock -o' | grep -o 'purpose [a-z0-9-]*'; T=$(date -d "-${1:-12} min" +%Y-%m-%dT%H:%M:%S)
for f in $(find . -path '*/work/*' -name '*.log' -newermt $T -not -path './*/src/*'); do grep -qaE '^(RESULT|MEASURED)' $f && { echo "== $f"; grep -a '^MEASURED' $f | cut -c1-120 | tail -12; grep -aE '^(RESULT|EXACT|DISK|STEP|SWITCH.*)' $f | grep -vE 'SHARED|WIDE|DENSE|HC_ROWS|PACKED|HEAD16' | grep -oE 'DISK.*|STEP.*|SWITCH.*|chats=[0-9]+ K=.|wall: [0-9.]+|no pauses: [0-9.]+|step median [0-9.]+ p95 [0-9.]+|EXACT.*' | paste -sd' ' | sed 's/chats/\nchats/g;s/DISK reads since the last result:/ disk/g'; }; done; true
