#!/bin/bash
# all.sh : marginf (746a6dad, base of clrace3's stack1c) as it was, then merge4f (everything) and merge4n (without the slots), then every check.
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; cd "$(dirname "$0")"
git -C $T/margin checkout -q --detach 746a6dad && bash build.sh $T/margin $T/marginf2 > build-marginf.log 2>&1 && mv $T/marginf $T/margin6f && mv $T/marginf2 $T/marginf
bash build.sh $T/merge4 $T/merge4f > build.log 2>&1
git -C $T/margin checkout -q --detach c0425ca1 && bash build.sh $T/margin $T/merge4n > build-noslots.log 2>&1
bash lists.sh > lists.log 2>&1 & bash check.sh > check.log 2>&1; bash noslots.sh > noslots.log 2>&1; wait; bash start.sh --cpu > start.log 2>&1; BUILD=$T/merge4f bash /srv/dev/projects/ds41-iq1m/clprefill/work/steptrace/look.sh --cpu > look.log 2>&1; echo "rc=$?" >> look.log; echo ALL DONE >> look.log
