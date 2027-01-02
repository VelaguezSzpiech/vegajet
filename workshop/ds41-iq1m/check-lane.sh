#!/bin/bash
# check-lane.sh LANE: independent check after each round (from dspark/check.sh). Prints what is missing; exit 1 = the round is sent back.
R=/srv/dev/projects/ds41-iq1m; W=$R/$1/work; S=$R/$1/src; bad=0; say(){ echo "FAILED CHECK: $*"; bad=1; }
while read -r f; do h=$(sha256sum "$f" | cut -d' ' -f1); awk -v h="$h" '$1==h&&NF>=5{ok=1} END{exit !ok}' "$W/SKILLS.txt" 2>/dev/null || say "SKILLS.txt has no valid line with a used rule for $f"; done < $W/skills.list
# (audit 2026-12-24) one line per version of a skill file is enough; it need not be rewritten every round
B=$(git -C $S merge-base iq1m/main HEAD); if [ "$B" != "$(git -C $S rev-parse HEAD)" ]; then mkdir -p $W/gtmp; o=$(TMPDIR=$W/gtmp python3 -B $R/gate/merge_gate.py $S $B HEAD 2>&1) || say "merge_gate.py: $(echo "$o" | grep -vE '^(none|skip|ok)' | head -8 | cut -c1-400)"; fi
[ -n "$(find $W/cards -name '*.log' -newer $W/.round 2>/dev/null | head -1)" ] || [ "$(git -C $S log -1 --no-merges --format=%ct HEAD)" -ge "$(stat -c %Y $W/.round)" ] || say "nothing built: no new commit and no card run in this round (UPDATE 47)"
[ -n "$(find $W/LOOP.tsv -newer $W/.round 2>/dev/null)" ] || say "the loop did not move in this round: run $R/loop.py $1 and do the step it names"
d=$(git -C $S status --porcelain -- ops core models planner include | head -5); [ -z "$d" ] || say "uncommitted engine changes: $d"
exit $bad
