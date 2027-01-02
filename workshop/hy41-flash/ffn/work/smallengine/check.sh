#!/bin/bash
# check.sh   all CPU checks of the engine with small launches on one page (check.log); checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/ffn/small; O=/srv/dev-bulk/builds/hy41/ffn/engine_small1; T=/srv/dev-bulk/builds/hy41/split9/wk/tools; V=/srv/dev-bulk/builds/hy41/plain/engine_same1/mod; X=$O/mod/vj_hy41_prefill_small.hsaco; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok
no() { ok=0; echo "NOT OK: $*"; }
{ date; echo "commit $(git -C $S rev-parse --short HEAD), engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; git -C $S diff --quiet HEAD || no "source not committed"; git -C $S diff --quiet $(cat $O/COMMIT) HEAD -- core tools ops include || no "engine of another source"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
[ "$(python3 /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
k=0; for m in $V/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) is not that of engine_same1"; done; echo "$k modules byte-equal to engine_same1 (measured in same1920a)"
cmp $X /srv/dev-bulk/builds/hy41/ffn/smallw/probe/mod/vj_hy41_prefill_small.hsaco && echo "small module: the one measured on the card (small64a)" || no "small module"
for h in "small 4ba4ff75" "sites_v2 4ae7c828"; do sha256sum $O/mod/vj_hy41_prefill_${h% *}.hsaco | grep "^${h#* }" | cut -c1-8 || no "hash of ${h% *}"; done
python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X; [ "$(python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X | grep -c 'PASS(')" = 4 ] || no gate; for t in hazard barrier; do python3 $T/hy41_${t}_check.py $X > /dev/null 2>&1 && echo "$t check: PASS" || no $t; done
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"; [ "$(grep -c 'DRY PASS' dry.log)" = 5 ] && [ "$(grep -c '^== dry' dry.log)" = 5 ] && [ dry.log -nt $O/hy41_prefill_engine ] || no dry; sort dry.log | uniq -c | grep -E ' (SMALL|SITES|PIECES) '; grep -qE '^SMALL 1: .* 13[46] in all' dry.log && grep -q '^SITES 84 of 84' dry.log && grep -q '^PIECES 166 small and 125 large' dry.log || no "forms of the lists"
cat plant.log; [ "$(grep -c '^PASS' plant.log)" = 7 ] && ! grep -q '^FAIL' plant.log && [ plant.log -nt $O/hy41_prefill_engine ] || no plant
echo "replay, 64 rows, 384 positions:"; grep -E '^(==|rc=)' replay.log; echo "(the stand-in returns zeros: equal logits and caches here say nothing about bits, only the lists, addresses and windows are tested)"; [ "$(grep -c '^rc=0' replay.log)" = 2 ] && ! grep -qE 'FATAL|FAIL' replay.log && [ replay.log -nt $O/hy41_prefill_engine ] || no replay
grep -E '^PASS small = today' flows.log; [ "$(grep -c "^PASS small = today" flows.log)" = 4 ] && ! grep -q FAIL flows.log || no "whole lists in the emulator"
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; tail -1 check.log
