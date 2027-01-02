#!/bin/bash
# check_wen.sh   all CPU checks of the engine with wide experts on one page (check.log); checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/decode3/w-wen; O=/srv/dev-bulk/builds/hy41/decode3/engine_wide1; T=/srv/dev-bulk/builds/hy41/split9/wk/tools; X=$O/mod/vj_hy41_prefill_wide.hsaco; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok
no() { ok=0; echo "NOT OK: $*"; }
{ date; echo "commit $(git -C $S rev-parse --short HEAD), engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; git -C $S diff --quiet HEAD || no "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || git -C $S diff --quiet $(cat $O/COMMIT) HEAD -- core tools ops include || no "engine of another source"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
[ "$(python3 /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
k=0; for m in /srv/dev-bulk/builds/hy41/prefill/engine_v18/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) is not that of engine_v18"; done; echo "$k modules byte-equal to engine_v18"
cmp $X /srv/dev-bulk/builds/hy41/decode3/wide/mod/vj_hy41_prefill_wide.hsaco && echo "wide module: the one measured on the card (wide64a)" || no "wide module"
n=$(python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X | grep -c 'PASS('); echo "strict gate, 64 registers: $n of 24"; [ $n = 24 ] || no gate; for t in hazard barrier; do python3 $T/hy41_${t}_check.py $X > /dev/null 2>&1 && echo "$t check: PASS" || no $t; done
dup=$(for m in $O/mod/*.hsaco; do strings $m | grep -oE '^vj_hy41_pre_(up|down)_[a-z0-9]+_v9_t[0-9]$' | sort -u; done | sort | uniq -d | wc -l); echo "new names in more than one module: $dup"; [ $dup = 0 ] || no "name twice"
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"; [ "$(grep -c 'DRY PASS' dry.log)" = 5 ] && [ dry.log -nt $O/hy41_prefill_engine ] || no dry; grep -m1 'EXPERTS 41 layers checked, wide 1' dry.log || no "41 layers"
cat plant.log | tail -1; grep -q '^PASS' plant.log && [ plant.log -nt $O/hy41_prefill_engine ] || no plant
echo "replay, 64 rows, 384 positions:"; grep -E '^(==|rc=)' replay.log; grep -E '^ARM ' replay.log | cut -c1-150; [ "$(grep -c '^rc=0' replay.log)" = 2 ] && ! grep -qE 'FATAL|FAIL' replay.log && [ replay.log -nt $O/hy41_prefill_engine ] || no replay
grep -E '^PASS wide = today' flows.log; [ "$(grep -c "^PASS wide = today" flows.log)" = 4 ] && ! grep -q FAIL flows.log || no "whole lists in the emulator"
grep -q '^PASS wide reads' /srv/dev-bulk/builds/hy41/decode3/wide/test_wide.log && tail -1 /srv/dev-bulk/builds/hy41/decode3/wide/test_wide.log | cut -c1-160 || no "bit test"
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; tail -1 check.log
