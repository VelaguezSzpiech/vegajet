#!/bin/sh
# check.sh SRC OUT: build + strict gate and both emulator tests, side by side. Run in the background without a timeout. Exit 0 = everything passed.
s=$1; o=$2; R=/srv/dev/opt/therock-7.12; mkdir -p $o; o=$(realpath $o)
rsync -a --delete --exclude .git $s/ $o/src/; cd $o/src  # a snapshot: edits during the check do not get into it
( sh tools/q4/build_q4.sh $o > $o/build.log 2>&1; echo $? > $o/build.rc ) &
for t in test_q4_tp3 test_q4_emu; do ( nice $R/lib/llvm/bin/clang++ -DQ4_EMU -O2 -std=c++20 -Wno-pass-failed -I. tests/$t.cpp -o $o/$t 2> $o/$t.err && nice $o/$t > $o/$t.log 2>&1; echo $? > $o/$t.rc ) & done; wait
echo "build exit $(cat $o/build.rc), $(grep -cE 'PASS\(' $o/build.log) kernels pass the gate"; grep -E "error|FAIL" -A2 $o/build.log | head -30
for t in test_q4_tp3 test_q4_emu; do echo "== $t exit $(cat $o/$t.rc)"; grep error -A3 $o/$t.err | head -20; tail -40 $o/$t.log 2>/dev/null; done
[ "$(cat $o/build.rc $o/test_q4_tp3.rc $o/test_q4_emu.rc | tr -d '\n')" = 000 ]
