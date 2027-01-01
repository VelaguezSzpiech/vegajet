#!/usr/bin/env bash
# usage: run.sh SRC OUT
set -u
export TMPDIR=/srv/dev/projects/qwen4-race/cleanup-build/tmp PYTHONDONTWRITEBYTECODE=1
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
src=$1; out=$2
cd "$src" || exit 1
nice -n 19 cmake --preset cpu-release -B "$out" > "$out.configure.log" 2>&1 || { echo CONFIGURE FAIL; exit 1; }
nice -n 19 cmake --build "$out" -j4 -- -k 0 > "$out.build.log" 2>&1; echo "build rc=$?"
cd "$out" && nice -n 19 ctest -j4 --timeout 900 > "$out.ctest.log" 2>&1; echo "ctest rc=$?"
tail -30 "$out.ctest.log"
