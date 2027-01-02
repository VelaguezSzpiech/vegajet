#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
src=$PWD/snap67
mkdir "$src"
rsync -a --exclude .git ../src/ "$src/"
for n in ar67 down67 head67 router67 up67 dn67; do
 (cd "$src"; git apply -C1 "../$n.patch")
 o=$PWD/build_$n; mkdir "$o"
 (nice -n19 sh ../../fused/work/check.sh "$src" "$o" > "$o/report" 2>&1 && echo 0 > "$o/rc" || echo 1 > "$o/rc") &
 until test -s "$o/test_q4_tp3.rc"; do sleep 10; done
 grep -qx 0 "$o/test_q4_tp3.rc"
 grep -qx 0 "$o/build.rc"
 if test -f "$o/rc"; then grep -qx 0 "$o/rc"; fi
done
wait
