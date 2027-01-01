#!/bin/bash
# check32.sh   all CPU checks of way 32 rows256 on one page (check.log); checked.ok only if everything passed for exactly this build. Judges finished logs, starts nothing but the verdict test.
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; S=$B/split10/w256; O=$B/split10/be32; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok; no() { ok=0; echo "NOT OK: $*"; }
# the stand-in has zero logits, so the program counts no length and ends with 5; what counts is that every compared line is equal and nothing else failed
zeros() { [ "$(grep -c '^END .*last logits equal, caches [1-9][0-9.]* MB equal (all logits are zero' $1)" = $2 ] && [ "$(grep -c '^END .*tokens and best logits equal' $1)" = $2 ] && ! grep -qE 'DIFFER|FATAL' $1; }
{ date; H=$(git -C $S rev-parse HEAD); echo "commit ${H:0:8}, engine $(sha256sum $O/hy41_prefill_engine | cut -c1-16)"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$H" ] || no "engine of another commit"; git -C $S merge-base --is-ancestor ae26812a HEAD || no "not on the final commit of way 31"
python3 ../rows256/modcheck32.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums; [ "$(python3 $R/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
[ "$(tail -1 proofs.log)" = "ALL PASS" ] && (cd $O/mod && sha256sum -c --quiet $W/proofs.ok) && echo "kernel proofs ALL PASS, same modules" || no "kernel proofs"
k=0; t=0; for m in $B/plain/engine_way31b/mod/*.hsaco; do t=$((t+1)); cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) is not that of way 31"; done; echo "$k of $t modules byte-equal to way 31"; [ $t = 23 ] || no "module list"
[ "$(grep -c '^DRY PASS' dry.log)" = 4 ] && [ "$(grep -c '^rc=0' dry.log)" = 4 ] && ! grep -q FATAL dry.log && echo "dry runs 4 of 4" || no dry
N=$(($(grep -c . plantlist32) + 7)); grep -v '^ok ' plants.log; grep -q "^PLANTS bad=0 of $N$" plants.log && [ "$(grep -c '^ok ' plants.log)" = "$N" ] && [ "$(sed -n 's/^source //p' plants.log)" = "$H" ] && [ "$(grep -c '^LISTS .* equal' plants.log)" = 6 ] && ! grep -q DIFFER plants.log && grep -q ALLDONE plants.log || no "plants or lists"
[ "$(sha256sum < $O/SHA256SUMS.engine | cut -c1-64)" = "$(cat rp/BUILD)" ] || no "replay of another build"
for x in arms:0 arms1920:0 endsA:5 endsB:5 endsC:5 plant:5 cover:5; do f=rp/${x%:*}.log; echo "replay ${x%:*} $(grep '^rc=' $f)"; [ "$(grep '^rc=' $f)" = "rc=${x#*:}" ] && ! grep -q FATAL $f || no "replay ${x%:*}"
  z=$(grep '^CHECK odd' $f | grep -vcE '^CHECK odd vj_hy41_(hc_site \+56|pre_relay_[rt]x \+80): [0-9]+ times, first 0x[0-9a-f]+00000000$'); s=$(grep -c 'CHECK SIZE' $f); [ "$z" = 0 ] && [ "$s" = 0 ] || no "${x%:*}: addresses outside every buffer $z, wrong sizes $s"; done
for p in A B C; do f=rp/ends$p.log; n=$(tr ',' '\n' < ends$p | grep -c .); zeros $f $n && grep -q "^ENDS ORDER rows256: $n lengths.*PASS$" $f && grep -q '^ENDS COVER rows256: 9 kernels.* 0 never.*PASS' $f && grep -q '^ENDS BEHIND 128 rows256.*PASS' $f && grep -q '^ROWS256 RAN rows256: .* 0 never in one: PASS' $f && echo "ends $p: $n of $n, every kind reached" || no "ends $p"; done
grep -qE '^END .*DIFFER' rp/plant.log && echo "planted ends: seen" || no "planted ends not seen"; grep -qE '^ENDS (COVER|BEHIND 128).*FAIL' rp/cover.log && echo "load without all kinds: refused" || no "cover control"
[ "$(grep -c '^ROOM card' rp/arms1920.log)" = 3 ] && grep '^ROOM' rp/arms1920.log || no "room"
cmp -s $S/ops/kernels/vj_hy41_prefill_relay.hip $B/plain/way31b/ops/kernels/vj_hy41_prefill_relay.hip && echo "exchange: same source as way 31" || no exchange
python3 -B verdict_test32.py > verdict_test.log 2>&1 && tail -1 verdict_test.log || { no "verdict test"; grep BAD verdict_test.log; }
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; cut -c1-240 check.log
