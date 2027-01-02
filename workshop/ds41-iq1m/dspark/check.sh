#!/bin/bash
# Independent check after each round. Prints what is missing; exit 1 = the round is sent back.
R=/srv/dev/projects/ds41-iq1m; W=$R/dspark/work; S=$R/dspark/src; bad=0; say(){ echo "FAILED CHECK: $*"; bad=1; }
while read -r f; do h=$(sha256sum "$f" | cut -d' ' -f1); awk -v h="$h" -v f="$f" '$1==h&&$2==f&&NF>=6{ok=1} END{exit !ok}' "$W/SKILLS.txt" 2>/dev/null || say "SKILLS.txt has no valid line with a used rule for $f"; done < $W/skills.list
[ "$W/SKILLS.txt" -nt "$W/.round" ] || say "SKILLS.txt was not written in this round"
B=$(git -C $S merge-base iq1m/main HEAD); if [ "$B" != "$(git -C $S rev-parse HEAD)" ]; then o=$(python3 -B $R/gate/merge_gate.py $S $B HEAD 2>&1) || say "merge_gate.py: $(echo "$o" | grep -vE '^(none|skip|ok)' | head -8 | cut -c1-400)"; fi
d=$(git -C $S status --porcelain -- ops core models planner include | head -5); [ -z "$d" ] || say "uncommitted engine changes: $d"
exit $bad
