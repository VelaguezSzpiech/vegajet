#!/bin/bash
# check.sh   judges the finished logs of the test version engine_v21t; checked.ok only if everything passed for exactly this build
cd "$(dirname "$0")"; R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; S=$B/plain/v21t; O=$B/plain/engine_v21t; V=$B/prefill/engine_v21; ok=1; export PYTHONDONTWRITEBYTECODE=1; rm -f checked.ok; no() { ok=0; echo "NOT OK: $*"; }
{ date; H=$(git -C $S rev-parse HEAD); echo "commit ${H:0:8}, engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$H" ] || no "engine of another commit"
[ "$(git -C $S rev-parse HEAD~1)" = "$(cat $V/COMMIT)" ] && [ "$(git -C $S diff --name-only HEAD~1)" = tools/hy41_prefill_engine.cpp ] && echo "one commit on top of engine_v21, one file: $(git -C $S diff --shortstat HEAD~1)" || no "base"
python3 modcheck21.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) && (cd $V && sha256sum -c --quiet SHA256SUMS.engine) && echo "engine_v21 unchanged" || no sums; k=0; for m in $V/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)); done; echo "$k of 23 modules byte-equal to engine_v21"; [ $k = 23 ] || no modules
[ "$(python3 $R/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] || no "decode stamp"
[ "$(grep -c '^DRY PASS' dry.log) $(grep -c '^rc=0' dry.log)" = "3 3" ] && ! grep -q FATAL dry.log && echo "dry runs 3 of 3" || no dry
N=$(($(grep -c . plantlist21) + 7)); grep -E '^PLANTS|^LISTS .*engine_v21' plants.log; grep -q "^PLANTS bad=0 of $N$" plants.log && [ "$(sed -n 's/^source //p' plants.log)" = "$H" ] && [ "$(grep -c '^LISTS .* equal' plants.log)" = 19 ] && ! grep -q DIFFER plants.log && grep -q ALLDONE plants.log || no "plants or lists"
grep -q "$(sha256sum < $O/SHA256SUMS.engine | cut -c1-64)" rp/BUILD || no "replay of another build"
for x in short plant nofull; do f=rp/$x.log; [ "$(grep '^rc=' $f)" = rc=5 ] && ! grep -q FATAL $f || no "replay $x"; z=$(grep '^CHECK odd' $f | grep -vcE '^CHECK odd vj_hy41_(hc_site \+56|pre_relay_[rt]x \+80): [0-9]+ times, first 0x[0-9a-f]+00000000$'); [ "$z" = 0 ] && ! grep -q 'CHECK SIZE' $f && [ "$(grep -c ' 0 outside their buffer' $f)" = 3 ] || no "$x: addresses"; done
[ "$(grep -c '^END 1 (1 tokens).*last logits DIFFER' rp/plant.log)$(grep -c '^END 2 (2 tokens).*caches .* DIFFER' rp/plant.log)$(grep -c '^END 3 of 64.*best logits DIFFER' rp/plant.log)" = 111 ] && echo "planted logit, cache row and token noticed in texts of 1, 2 and 3 tokens" || no plants
grep -q '^ROWS128 RAN rows128all: .*FAIL' rp/nofull.log && echo "list without long texts: refused by the count" || no count
[ "$(grep -c FATAL refuse.log)" = 6 ] && echo "wrong lengths refused: 6 of 6" || no refusals
J=$O/junk; for x in short v21 v21same8 v21exact fixedshort fixedv21; do [ "$(grep -c '^JUNK CHECK PASS$' junk/$x.log)" = 1 ] && ! grep -qE 'FATAL|JUNK FAIL' junk/$x.log && echo "junk memory, $x: $(grep '^JUNK:' junk/$x.log | cut -c1-150)" || no "junk $x"; done
for x in 1 2 3 4; do grep -q '^JUNK CHECK FAIL$' junk/plant$x.log || no "junk plant $x"; done; echo "junk controls 1 to 4 looked at"; tail -1 junk/cover.log; grep -q '^COVER used 99, covered 99, gaps 0$' junk/cover.log || no "zero words"
for f in $J/replay_t $J/replay_v21; do [ $f -nt $O/obj/hy41_prefill_engine.o ] || no "old $f"; done
python3 -B verdict_test.py > verdict_test.log; tail -1 verdict_test.log; grep -q '^VERDICT TEST PASS' verdict_test.log || no verdict
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; cut -c1-200 check.log
