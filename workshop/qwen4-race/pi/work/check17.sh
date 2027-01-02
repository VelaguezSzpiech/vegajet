#!/bin/bash
# Chain full checks of isolated candidates without overlapping more than two emulators.
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
run_after() {
    local pid=$1 src=$2 out=$3
    while ps -o stat= -p "$pid" | grep -q '^[^Z]'; do sleep 5; done
    ../../fused/work/check.sh "$PWD/$src" "$PWD/$out" >"$out.log" 2>&1
}
run_after 3219123 snapidx idx17 &
a=$!
run_after 3222783 snappref pref17 &
b=$!
wait "$a" "$b"
