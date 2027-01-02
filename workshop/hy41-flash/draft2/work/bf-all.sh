#!/bin/bash
# bf-all.sh   unit test, build of the changed engine, the replays before and after
cd /srv/dev/projects/hy41-flash/draft2/work; H=/srv/dev/projects/hy41-flash/heavy.sh; O=/srv/dev-bulk/builds/hy41/draft2/bf; S=/srv/dev-bulk/builds/hy41/draft2/w6
$H bash -c "cd $S && TMPDIR=$O/tmp g++ -std=c++20 -O1 -w -I. -Iinclude tests/test_hy41_draft_engine.cpp -o $O/test_draft && timeout 300 $O/test_draft && timeout 300 $O/test_draft q8" > bf-unit.log 2>&1; grep -E "PASS|FAIL|refused|error" bf-unit.log
$H bash bf-build.sh after > bf-build-after.log 2>&1; tail -1 bf-build-after.log; grep -q '^rc=0' bf-build-after.log || exit 1
for s in climb81 n7; do for w in before after; do $H bash bf-replay.sh $w $s > bf-$s-$w.log 2>&1; echo "$s $w $(tail -1 bf-$s-$w.log)"; done; done
$H bash bf-replay.sh after mix > bf-mix-after.log 2>&1; $H bash bf-replay.sh before mix > bf-mix-before.log 2>&1; tail -qn1 bf-mix-*.log; echo ALL DONE
