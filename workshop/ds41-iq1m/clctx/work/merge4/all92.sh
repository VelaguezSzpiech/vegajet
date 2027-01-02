#!/bin/bash
# all92.sh : behind build.sh of merge4e: every CPU check of the new default
[ -n "${FREE_BY:-}" ] || FREE_BY=1 exec python3 -I -B /srv/dev/projects/ds41-iq1m/clctx/work/free.py bash "$0" "$@" # stands still for the whole length of a card run
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; cd "$(dirname "$0")"; while ! grep -q "^BUILT" build-merge4e.log; do pgrep -f "build.sh $T/merge4 $T/merge4e" >/dev/null || { echo "build failed"; exit 1; }; sleep 3; done
diff <(cd $T/merge4f/obj; sha256sum *.o) <(cd $T/merge4e/obj; sha256sum *.o) > objects92.diff; bash check92.sh > check92.log 2>&1; bash start92.sh --cpu > start92.log 2>&1; echo "rc=$?" >> start92.log; BUILD=$T/merge4e bash /srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/look.sh --cpu > look92.log 2>&1; echo "rc=$?" >> look92.log; echo ALLDONE
