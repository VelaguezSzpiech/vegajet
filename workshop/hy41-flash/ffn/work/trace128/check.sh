#!/bin/bash
# check.sh   CPU checks of the traced engine with 128 rows (way 31 rows128all) and of the sheet for it; checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); B=/srv/dev-bulk/builds/hy41; S=$B/ffn/trace128; O=$B/ffn/engine_trace3; X=$B/plain/engine_way31; G=$B/ffn/lists31; T=$W/../trace; B26="$B/ffn/engine_trace2/dump-trace64b/trace.txt $T/lists/bundle.txt"; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok; no() { ok=0; echo "NOT OK: $*"; }
{ date; H=$(git -C $S rev-parse HEAD); echo "commit ${H:0:8}"; [ -z "$(git -C $S status --porcelain)" ] || no "source not committed"; [ "$(cat $O/COMMIT)" = "$H" ] || no "build of another commit"
[ -z "$(git -C $S diff --name-only 8c01a729 HEAD -- core ops tests include)" ] && echo "only the engine file differs from way 31 (8c01a729)" || no "core or kernels differ"
[ "$(cat $X/COMMIT)" = "$(git -C $S rev-parse 8c01a729)" ] && [ "$(cat $G/COMMIT)" = "$H" ] && [ "$(grep -cE '^(exact64|rows128|rows128all) arms: equal to 8c01a729' $G/go.log)" = 3 ] && grep -q '^rows128all trace mode: .* equal' $G/go.log && ! grep -q FATAL $G/go.log && echo "launch lists of exact64, rows128 and rows128all byte-equal to those of 8c01a729, the source of plain's engine_way31; trace mode too" || no "lists against way 31"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
k=0; for m in $X/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) differs from plain's build"; done; echo "$k modules byte-equal to engine_way31"; [ $k -ge 21 ] || no "too few modules"
[ "$(python3 /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of 2"; [ "$(grep -c 'DRY PASS' dry.log)" = 2 ] && [ dry.log -nt $O/hy41_prefill_engine ] || no dry
cmp <(cut -d'|' -f1,2 lists/bundle.txt | awk '{print $2,$3,$4,$5,$6,$7,$8,$9,$10}') <(awk '{print $2,$3,$4,$5,$6,$7,$8,$9,$10}' $T/lists/bundle.txt | cut -d'|' -f1,2) && echo "way 26 in this engine: same launches, grids, bytes and kernels as in trace64b" || no "way 26 differs from trace64b"
[ "$(awk '{print $2}' lists/rows128all.txt | sort -nu | tr '\n' ' ')" = "0 128 256 1536 1664 1792 " ] && echo "six batches of 128 rows in the lists" || no "positions"
[ "$(grep -c '^rc=0' replay.log)" = 1 ] && ! grep -qE 'FATAL|FAIL' replay.log && [ replay.log -nt $O/replay ] && echo "replay: rc=0" || no replay
python3 -I - $O/replay-rows128all.txt <<'P' || no "trace of the replay"
import sys, collections
L = [l.split() for l in open(sys.argv[1])]; c = collections.Counter(q[0] + (q[1] if q[0] == 'B' else '') for q in L); print('trace of the replay, 2 batches of 128:', dict(c)); assert (c['B0'], c['B1'], c['B2'], c['E']) == (2, 2, 2, 82) and c['L'] > 2 * 3 * 1600 and all(len(q) == 3 + 128 * 16 for q in L if q[0] == 'E')
P
python3 real128.py > real128.log && python3 $T/sheet.py $O/real128.txt lists/rows128all.txt --old $B26 > synth-rows128all.log && [ "$(grep -c 'trace64b ran way 26 (bundle) with 64 rows, the same sums; n and us/lch belong to a batch of 128 rows here, 64 there' synth-rows128all.log)" = 2 ] && echo "sheet with the real expert choices of trace64b in batches of 128 and made-up times: blocks add up, compared with trace64b, note above both tables" || no "sheet 128"; tail -3 real128.log
python3 $T/sheet.py $B26 | cmp - <(python3 /srv/dev-bulk/builds/hy41/ffn/gaps/sheet_before.py $B26) && echo "sheet on trace64b: same page as before the change for 128 rows" || no "sheet on trace64b"
sed 's/vj_hy41_pre_plan_keep|/vj_hy41_pre_plan_x|/' $O/real128.txt > $O/bad.txt; python3 $T/sheet.py $O/bad.txt lists/rows128all.txt > /dev/null 2> bad.err && no "unknown kernel accepted" || { grep -q 'not known' bad.err && echo "unknown kernel refused" || no "refused for another reason"; }; rm -f $O/bad.txt bad.err
./basecheck.sh || no "base of way 31"; ./basecheck.sh hy41/ffn-trace128 && no "a changed engine was not refused" || echo "refused as it should be (test with a changed engine)"
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -n 1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine $T/sheet.py > checked.ok; tail -n 1 check.log
