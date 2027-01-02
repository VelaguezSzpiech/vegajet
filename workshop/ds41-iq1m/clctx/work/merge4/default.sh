#!/bin/bash
# default.sh : build of the last commit (merge4d) and every check of it. Kernels and core are those of merge4f.
[ -n "${FREE_BY:-}" ] || FREE_BY=1 exec python3 -I -B /srv/dev/projects/ds41-iq1m/clctx/work/free.py bash "$0" "$@" # stands still for the whole length of a card run
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; cd "$(dirname "$0")"; bash build.sh $T/merge4 $T/merge4d > build-default.log 2>&1 || { echo "build failed"; exit 1; }
diff <(cd $T/merge4f/obj; sha256sum *.o) <(cd $T/merge4d/obj; sha256sum *.o) > objects.diff; bash check.sh > check.log 2>&1; bash start.sh --cpu > start.log 2>&1; BUILD=$T/merge4d bash /srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/look.sh --cpu > look.log 2>&1; echo "rc=$?" >> look.log; echo ALL DONE >> look.log
