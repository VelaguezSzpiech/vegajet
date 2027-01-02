#!/bin/bash
# proofs.sh   the kernel proofs of way 32 on one page (proofs.log); proofs.ok only if ALL PASS, for exactly these modules. Starts nothing.
cd "$(dirname "$0")"; X=../rows256; O=/srv/dev-bulk/builds/hy41/split10/r256; ok=1; rm -f proofs.ok; no() { ok=0; echo "NOT OK: $*"; }
{ date; n=0; t=0; while read -r l p k a; do t=$((t+1)); f=$X/bits/$l-$p-plant$k.log; w=PASS; [ $k = 0 ] || w=DIFFERS; grep -q "^RESULT $l $p .*$w" $f 2>/dev/null && ! grep -q Error $f && { [ $k != 0 ] || ! grep -q DIFFER $f; } && n=$((n+1)) || no "layer $l at $p, plant $k"; done < $X/list1
while read -r l p k a; do t=$((t+1)); f=$X/bits/$l-$p-plant$k-more0.log; grep -q "^RESULT $l $p .*PASS" $f 2>/dev/null && ! grep -qE "DIFFER|Error" $f && n=$((n+1)) || no "last layer $l at $p"; done < $X/list2; echo "bits, 256 rows against 4 x 64, machine code, real weights: $n of $t as wanted (8 of them planted errors)"; [ $n = 54 ] || no "number of cases"
grep -q '^RESULT plan256 plant0 PASS' $X/plan256-plant0.log && grep -q '^RESULT plan256 plant0 PASS' $X/plan256-real.log && grep -q 'plant1 DIFFERS' $X/plan256-plant1.log && grep -q 'plant2 DIFFERS' $X/plan256-plant2.log && echo "plans: made and real routing equal, two plants differ" || no plans
grep -q '^PASS checks of the engine for 256 rows, 0 failures' $X/checks.log && echo "list checks of the engine" || no checks
grep -q '^PASS$' $X/gate_bounds.log && echo "gate and addresses" || no "gate, addresses"
grep -q '^PASS 256 rows: .* 0 failures' $X/relay256.log && [ "$(grep -c '^PASS object' $X/object.log)" = 5 ] && ! grep -q '^FAIL' $X/object.log && echo "exchange at 256 rows with a lost card" || no exchange
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > proofs.log 2>&1
[ "$(tail -1 proofs.log)" = "ALL PASS" ] && (cd $O/mod && sha256sum *.hsaco) > proofs.ok; cat proofs.log | cut -c1-160 | tail -${1:-70}
