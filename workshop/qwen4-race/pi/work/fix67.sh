#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
o=$PWD/build_hc67
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
grep -qx 0 "$o/build.rc"; grep -qx 0 "$o/test_q4_tp3.rc"
cp ../src/tests/test_q4_emu.cpp "$o/recheck.cpp"
(cd "$o/src"; nice -n19 /srv/dev/opt/therock-7.12/lib/llvm/bin/clang++ -DQ4_EMU -O2 -std=c++20 -Wno-pass-failed -I. "$o/recheck.cpp" -o "$o/recheck" && nice -n19 stdbuf -oL "$o/recheck" > "$o/recheck.log" 2>&1) || exit 1
echo 0 > "$o/recheck.rc"
for sym in hc_check{2..6}; do
 python3 ../../fused/work/waves.py "$o/vj_q4_hc_ple.co" | grep -w "vj_q4_$sym" > "$o/wave_$sym"
 v=$(awk '{print $4}' "$o/wave_$sym"); ((v>=28 && v<=40))
 awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$o/build.log"
done
repo add -u; repo diff --cached --check
for f in $(repo diff --cached --name-only); do if [[ $f = tests/test_q4_emu.cpp ]]; then ref=$o/recheck.cpp; else ref=$o/src/$f; fi; repo show ":$f" | cmp - "$ref"; done
repo commit -m 'Reduce short HC checks across lanes with exact two through six row dot counts'
printf '\n- READY %s hc67 PASS after emulator fixture fix (build, gate and TP3 unchanged, test_q4_emu rerun alone). Coordinator compare VJ_Q4_OLD_HC_CHECK=1 vs unset with E=$W/build_hc67/vj_q4_engine and UPDATE 67 commands.\n' "$(repo rev-parse --short HEAD)" >>NOTES.md
bash chain67.sh
