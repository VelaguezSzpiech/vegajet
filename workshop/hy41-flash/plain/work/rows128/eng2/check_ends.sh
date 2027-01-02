#!/bin/bash
# check_ends.sh   all CPU checks of the text end runs of way 29 (check.log); checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/plain/rows128; O=/srv/dev-bulk/builds/hy41/plain/engine_rows2; P=/srv/dev-bulk/builds/hy41/plain/engine_rows1; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok; . ./ends.sh
no() { ok=0; echo "NOT OK: $*"; }
{ date; echo "commit $(git -C $S rev-parse --short HEAD), engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || no "engine of another commit"
[ "$(git -C $S diff --name-only a1b85eba HEAD)" = tools/hy41_prefill_engine.cpp ] && echo "since the approved run rows1920a (a1b85eba) only the test part of tools/hy41_prefill_engine.cpp has changed" || no "more than the tool changed"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums; k=0; for m in $P/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)); done; echo "$k modules byte-equal to those of rows1920a"; [ $k = 20 ] || no modules
[ "$(python3 $R/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] || no "decode stamp"
[ "$(grep -c '^DRY PASS' dry.log)" = 2 ] && [ "$(grep '^rc=' dry.log | tr '\n' ' ')" = "rc=0 rc=0 rc=1 " ] && echo "dry runs a and b pass, 127 tokens (no batch of 128) refused" || no dry
grep -q "$(sha256sum $O/hy41_prefill_engine | cut -c1-64)" replay.sha || no "replay of another build"
for x in a:13 b:7; do n=${x%:*}; c=${x#*:}; f=replay-$n.log; e=$(grep -c '^END .*last logits equal, .* equal (all logits are zero' $f); d=$(grep -c '^END .*8 tokens decoded after it, tokens and best logits equal' $f); echo "replay $n: $e of $c lengths, decoded behind $d (zeros from the stand-in: lists, addresses, schedule); $(grep '^ENDS COVER' $f)"
 [ $e = $c ] && [ $d = $c ] && grep -q '^ENDS COVER .*: PASS$' $f && ! grep -qE 'FATAL|DIFFER' $f && grep -q '^rc=5' $f && [ "$(grep -c ' 0 outside their buffer' $f)" = 3 ] || no "replay $n"; done
f=replay-plant.log; [ "$(grep -c '^END 129 .*last logits DIFFER' $f)$(grep -c '^END 130 .*caches .* DIFFER' $f)$(grep -c '^END 131.*best logits DIFFER' $f)$(grep -c '^END .*DIFFER' $f)" = 1113 ] && echo "planted: a logit, a cache row and a decoded token are caught" || no plants
for n in 0 1; do grep -q '^ENDS COVER .*never reached' replay-cover$n.log && ! grep -q '^rc=0' replay-cover$n.log && echo "list without one kind is refused: $(grep '^ENDS COVER' replay-cover$n.log)" || no "cover $n"; done
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; cut -c1-260 check.log
