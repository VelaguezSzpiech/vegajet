#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
R=$VEGAJET_ROCM_PATH; o=$PWD/final_ar69
mkdir -p "$o"
rsync -a --exclude .git ../src/ "$o/src/"
cd "$o/src"
(sh tools/q4/build_q4.sh "$o" > "$o/build.log" 2>&1 && echo 0 > "$o/build.rc" || echo 1 > "$o/build.rc") &
(nice "$R/lib/llvm/bin/clang++" -DQ4_EMU -O2 -std=c++20 -Wno-pass-failed -I. tests/test_q4_emu.cpp -o "$o/test_q4_emu" 2> "$o/test_q4_emu.err" && nice "$o/test_q4_emu" > "$o/test_q4_emu.log" 2>&1 && echo 0 > "$o/test_q4_emu.rc" || echo 1 > "$o/test_q4_emu.rc") &
# TP3 ran once on the check.sh snapshot. Confirm its used code is unchanged by comparing garbage-collected binaries, do not run again.
for dir in build_ar69 final_ar69; do
 (cd "$TMPDIR/$dir/src"; nice "$R/lib/llvm/bin/clang++" -DQ4_EMU -O2 -std=c++20 -Wno-pass-failed -I. -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,--build-id=none -s tests/test_q4_tp3.cpp -o "$o/tp3.$dir")
done
cmp "$o/tp3.build_ar69" "$o/tp3.final_ar69" && echo 'TP3 reachable code identical'
wait
for f in build test_q4_emu; do grep -qx 0 "$o/$f.rc"; done
python3 "$TMPDIR/../../fused/work/waves.py" "$o/vj_q4_hc_ple.co" vj_q4_ar_compact vj_q4_ar_trace
grep -E 'vj_q4_ar_(compact|trace)' "$o/build.log"
echo PASS
