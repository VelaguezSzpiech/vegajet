#!/bin/bash
# check_rows128.sh   all CPU checks of way 29 rows128 on one page (check.log); checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/plain/rows128; O=/srv/dev-bulk/builds/hy41/plain/engine_rows1; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok
no() { ok=0; echo "NOT OK: $*"; }
{ date; echo "commit $(git -C $S rev-parse --short HEAD), engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16), module rows128 $(sha256sum $O/mod/vj_hy41_prefill_rows128.hsaco | cut -c1-16)"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || no "engine of another commit"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
[ "$(python3 $R/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
k=0; for m in /srv/dev-bulk/builds/hy41/prefill/engine_v20/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) is not that of engine_v20"; done; echo "$k modules byte-equal to engine_v20"; [ $k = 19 ] || no "19 modules"
n=0; for p in 0 896 1792; do for l in 0 1 10 15 17 20 30 41 42; do f=../bits/$l-$p-plant0.log; grep -q "^RESULT $l $p .*PASS$" $f && ! grep -qE 'DIFFER|NOT ALIVE|Error' $f && n=$((n+1)) || no "bits layer $l at $p"; done; done; echo "bit test on the machine code: $n of 27 cases equal, 128 rows against 2 x 64"
for f in 20-896-plant1 20-0-plant2 17-1792-plant3; do grep -q '^RESULT .*DIFFERS' ../bits/$f.log && ! grep -q Error ../bits/$f.log && echo "planted error $f: differs, as it must" || no "planted $f"; done
[ "$(grep -c '^PASS object' ../object.log)" = 2 ] && [ "$(grep -o '\[[0-9, ]*\]$' ../object.log | sort -u)" = '[0, 0, 0, 0, 0]' ] && echo "exchange on the machine code, boxes for 128: 128 and 64 rows right" || no exchange; tail -1 ../relay-sizes.log; grep -q '^PASS change of size: .* 0 failures' ../relay-sizes.log || no "exchange, change of size"
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"; [ "$(grep -c 'DRY PASS' dry.log)" = 3 ] && ! grep -q FATAL dry.log || no dry; grep -E "^ROWS128 (buffers|128)" dry.log | sort -u; grep -q '^ROWS128 buffers for 128 rows, 570 lists' dry.log || no "tails of same8"
cat plant.log | tail -1; grep -q '^PASS 5 of 5' plant.log || no plant
grep -E '^(==|rc=)' replay.log; [ "$(grep -c '^rc=' replay.log)" = 2 ] && [ "$(grep '^rc=' replay.log | tr '\n' ' ')" = "rc=0 rc=5 " ] && ! grep -qE 'FATAL|DIFFER' replay.log || no replay
e=$(grep -c '^END .*last logits equal, .* equal (all logits are zero' replay.log); d=$(grep -c '^END .*tokens and best logits equal' replay.log); echo "replay: text ends equal $e, decoded behind them $d of 128 (zeros from the stand-in: lists, addresses and schedule only)"; [ $e = 128 ] && [ $d = 128 ] || no ends
grep -q "$(sha256sum $O/hy41_prefill_engine | cut -c1-64)" replay.log || no "replay of another build"
k=$(grep '^CHECK odd' replay.log | grep -vE '^CHECK odd vj_hy41_(hc_site \+56|pre_relay_[rt]x \+80): [0-9]+ times, first 0x[0-9a-f]+00000000$' | wc -l); z=$(grep -c 'CHECK SIZE' replay.log); u=$(grep -c ' 0 outside their buffer' replay.log); echo "addresses outside every buffer: $k, wrong sizes $z, uploads clean on $u of 6"; [ $k = 0 ] && [ $z = 0 ] && [ $u = 6 ] || no addresses
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; cat check.log | cut -c1-260
