#!/bin/bash
# check31.sh   all CPU checks of way 31 rows128all on one page (check.log); checked.ok only if everything passed for exactly this build. Judges finished logs, starts nothing.
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; S=$B/plain/way31b; O=$B/plain/engine_way31b; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok
# the stand-in has no numbers: logits are zero, the program ends with 5 and counts no length; what counts is that every compared line is equal and nothing else failed
zeros() { [ "$(grep -c '^END .*last logits equal, caches [1-9][0-9.]* MB equal (all logits are zero' $1)" = $2 ] && [ "$(grep -c '^END .*tokens and best logits equal' $1)" = $2 ] && ! grep -qE 'DIFFER|FATAL' $1; }
no() { ok=0; echo "NOT OK: $*"; }
{ date; H=$(git -C $S rev-parse HEAD); echo "commit ${H:0:8}, engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$H" ] || no "engine of another commit"
python3 modcheck31.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
[ "$(python3 $R/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
k=0; t=0; for m in $B/split10/be2/mod/*.hsaco; do t=$((t+1)); cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) is not that of split10/be2"; done; echo "$k of $t modules byte-equal to split10/be2"; [ $t -ge 20 ] || no "module list"
cmp $B/plain/engine_rows2/mod/vj_hy41_prefill_rows128.hsaco $O/mod/vj_hy41_prefill_rows128.hsaco && echo "module rows128 byte-equal to engine_rows2" || no "module rows128"
n=0; while read -r l p; do f=../rows31/bits/$l-$p-plant0.log; grep -q "^RESULT $l $p .*PASS$" $f && ! grep -qE 'DIFFER|Error' $f && n=$((n+1)) || no "bits layer $l at $p"; done < <(for p in 0 128 384 512 896 1792; do for l in 0 1 10 17 20 41; do echo $l $p; done; done; echo 30 0; echo 42 1792)
for p in 0 896 1792; do f=../rows31/bits/41-$p-last.log; grep -q '^RESULT 41 .*PASS$' $f && ! grep -qE 'DIFFER|Error' $f && n=$((n+1)) || no "bits layer 41 as last layer at $p"; done; echo "bit test on the machine code: $n of 41 cases equal, 128 rows with the kernels of 30 and 26 against 2 x 64 of same8"; [ $n = 41 ] || no bits
for f in 20-896-plant1 20-0-plant2 17-1792-plant4; do grep -q '^RESULT .*DIFFERS' ../rows31/bits/$f.log && ! grep -q Error ../rows31/bits/$f.log && echo "planted error $f: differs, as it must" || no "planted $f"; done
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"; [ "$(grep -c '^== dry' dry.log)" = 3 ] && [ "$(grep -c 'DRY PASS' dry.log)" = 3 ] && [ "$(grep -c '^rc=0' dry.log)" = 3 ] && ! grep -q FATAL dry.log || no dry
grep -v '^ok ' plants.log; N=$(($(grep -c . plantlist31) + 7)); grep -q "^PLANTS bad=0 of $N$" plants.log && [ "$(grep -c '^ok ' plants.log)" = "$N" ] && [ "$(sed -n 's/^source //p' plants.log)" = "$H" ] && [ "$(grep -c '^LISTS .* equal' plants.log)" = 15 ] && ! grep -q DIFFER plants.log && grep -q ALLDONE plants.log || no "plants or lists"
grep -q "$(sha256sum < $O/SHA256SUMS.engine | cut -c1-64)" rp/BUILD || no "replay of another build"
for x in arms:0 arms1920:0 endscard:5 ends29:5 endsa:5 endsb:5 plant:5 cover0:5 cover1:5; do f=rp/${x%:*}.log; echo "replay ${x%:*} $(grep '^rc=' $f)"; [ "$(grep '^rc=' $f)" = "rc=${x#*:}" ] && ! grep -q FATAL $f || no "replay ${x%:*}"
  z=$(grep '^CHECK odd' $f | grep -vcE '^CHECK odd vj_hy41_(hc_site \+56|pre_relay_[rt]x \+80): [0-9]+ times, first 0x[0-9a-f]+00000000$'); s=$(grep -c 'CHECK SIZE' $f); [ "$z" = 0 ] && [ "$s" = 0 ] || no "${x%:*}: addresses outside every buffer $z, wrong sizes $s"; done
grep -qE '^END .*DIFFER|^ENDS PLANTED|differ' rp/plant.log || no "planted ends not seen"
grep -hE '^ENDS (COVER|BEHIND)' rp/endsa.log | cut -c1-160; grep -h '^ENDS BEHIND' rp/endsb.log | cut -c1-160
x=$(sed -n 's/^ENDS PARTLY FILLED rows128all \([a-z0-9_]*\): 0 launches.*/\1/p' rp/endsb.log); [ "$x" = vj_hy41_pre_attend_window ] && echo "endsb has only lengths above 1024: the one kernel not reached there is $x (positions below 512); endsa and the card list reach it" || no "endsb: kernels not reached: $x"
 grep -q '^ENDS COVER rows128all: 9 kernels.* 0 never.*PASS' rp/endsa.log && zeros rp/endsa.log 13 && zeros rp/endsb.log 7 && [ "$(cat rp/endsa.log rp/endsb.log | grep -c '^ENDS BEHIND 128 .*PASS')" = 2 ] || no "cover of the ends"
f=rp/ends29.log; [ "$(grep -cE '^ENDS (COVER|BEHIND 128) rows128: .*PASS$' $f)" = 2 ] && zeros $f 7 && ! grep -q rows128all: $f && echo "card list for way 29 alone: 7 of 7" || no "card list 29"
f=rp/endscard.log; [ "$(sed -n 's/^END \([0-9]*\) .* against exact64: .*/\1/p' $f | uniq | tr '\n' ',')" = "$(cat endslist)," ] && [ "$(grep -c '^ENDS COVER.*PASS' $f)" = 2 ] && [ "$(grep -c '^ENDS BEHIND 128 .*PASS' $f)" = 2 ] && zeros $f 14 && echo "card list $(cat endslist): 14 of 14, both ways cover every kind" || no "card list"
python3 -B verdict_test.py > verdict_test.log 2>&1 && tail -1 verdict_test.log || no "verdict test on real lines"
grep -qE '^ROWS128 RAN rows128all: 30 batches of 128 rows, 10 kernels of its own, 0 never in one: PASS$' rp/arms1920.log && echo "arms over 1920 positions: every kernel counted in batches of 128" || no "count in the arms"
grep -q '^ROWS128 RAN rows128all: .* never in one: FAIL' rp/cover1.log && echo "count control (only position 0 at 128 rows): refused" || no "count control"
for c in 0 1; do grep -qE '^ENDS (COVER|BEHIND 128).*FAIL' rp/cover$c.log && echo "cover control $c: refused" || no "cover control $c"; done
[ "$(grep -c '^PASS object' ../rows128/object.log)" = 2 ] && grep -q '^PASS change of size: .* 0 failures' ../rows128/relay-sizes.log && cmp -s $S/tests/test_hy41_prefill_relay.cpp $B/plain/rows128/tests/test_hy41_prefill_relay.cpp && cmp -s $O/mod/vj_hy41_prefill_relay.hsaco $B/plain/engine_rows2/mod/vj_hy41_prefill_relay.hsaco && echo "exchange 128/64: proof of way 29 stands, same module and test" || no exchange
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; cut -c1-240 check.log
