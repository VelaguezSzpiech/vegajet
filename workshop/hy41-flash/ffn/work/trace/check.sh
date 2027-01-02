#!/bin/bash
# check.sh   CPU checks of the traced engine and of the sheet, for the ways attsmall (30) and bundle (26); checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/ffn/trace; O=/srv/dev-bulk/builds/hy41/ffn/engine_trace2; X=/srv/dev-bulk/builds/hy41/split10/be/mod; Q=/srv/dev/projects/hy41-flash/decode3/work/trace; T64=/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; rm -f checked.ok; no() { ok=0; echo "NOT OK: $*"; }
{ date; echo "commit $(git -C $S rev-parse --short HEAD)"; git -C $S diff --quiet HEAD || no "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || no "build of another commit"
for c in 523d4287 caad8543; do [ -z "$(git -C $S diff --name-only $c HEAD -- core ops tests)" ] && echo "only the engine file differs from $c" || no "core or kernels differ from $c"; done
G=/srv/dev-bulk/builds/hy41/ffn/lists26
[ "$(grep -cE '^(exact64|attsmall|bundle) arms: equal to 523d4287' $G/go.log)" = 3 ] && [ "$(grep -c 'trace mode: .* equal' $G/go.log)" = 2 ] && [ "$(cat $G/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] && [ "$(cat /srv/dev-bulk/builds/hy41/split10/be/COMMIT)" = "$(git -C $S rev-parse 523d4287)" ] && echo "launch lists of exact64, attsmall and bundle byte-equal to those of 523d4287, the source of bundle1920a's build" || no "lists against bundle1920a"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
k=0; for m in $X/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no "$(basename $m) differs from split's build"; done; echo "$k modules byte-equal to those split built for way 26"
[ "$(python3 /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp 0875ce182ba98bf5" || no "decode stamp"
echo "dry runs: $(grep -c 'DRY PASS' dry.log) of 3"; [ "$(grep -c 'DRY PASS' dry.log)" = 3 ] && [ dry.log -nt $O/hy41_prefill_engine ] || no dry
cmp lists/fullwide.txt $Q/dry/trace.txt && echo "lists of fullwide byte-equal to those of trace64a: the trace changes no list" || echo "lists of fullwide differ from trace64a (see below)"
[ "$(grep -c '^rc=0' replay.log)" = 2 ] && ! grep -qE 'FATAL|FAIL' replay.log && [ replay.log -nt $O/replay ] && echo "replay: 2 of 2 rc=0" || no replay
for w in attsmall bundle; do python3 -I - $O/replay-$w.txt <<'P' || no "trace of the replay $w"
import sys, collections
c = collections.Counter(l.split()[0] + (l.split()[1] if l[0] == 'B' else '') for l in open(sys.argv[1])); print('trace of the replay, 3 batches:', dict(c)); assert (c['B0'], c['B1'], c['B2'], c['E']) == (3, 3, 3, 123) and c['L'] > 3 * 3 * 1600
P
python3 synth.py lists/$w.txt $O/syn-$w.txt > /dev/null && python3 sheet.py $O/syn-$w.txt lists/$w.txt --old $T64 $Q/dry/trace.txt > synth-$w.log && echo "sheet on a made-up trace of $w: blocks add up, compared with trace64a" || no "sheet $w"; done
python3 sheet.py $T64 $Q/dry/trace.txt | cmp - $Q/trace64a.sheet && echo "sheet on trace64a: same page as decode3's" || no "sheet on the old trace"
sed 's/vj_hy41_pre_plan_s|/vj_hy41_pre_plan_x|/' $O/syn-attsmall.txt > $O/bad.txt; python3 sheet.py $O/bad.txt lists/attsmall.txt > /dev/null 2> bad.err && no "unknown kernel accepted" || { grep -q 'not known' bad.err && echo "unknown kernel refused" || no "refused for another reason"; }; rm -f $O/bad.txt bad.err
python3 synth.py lists/attsmall.txt $O/syn128.txt 128 > /dev/null && python3 sheet.py $O/syn128.txt lists/attsmall.txt 0:384 | grep -q '3 batches' && echo "arithmetic of the sheet for 128 rows runs (made-up numbers on lists of 64 rows; real lists need plain's way)" || no "sheet 128"; rm -f $O/syn128.txt
for w in attsmall bundle; do [ "$(grep -c 'NOTE on "before" and "diff": trace64a ran fullwide, other sums in products and latents' synth-$w.log)" = 2 ] || no "note missing in the sheet of $w"; done; echo "note about fullwide stands above both tables"
./basecheck.sh || no "base of way 26"; ./basecheck.sh caad8543 || no "the base itself was refused"; ./basecheck.sh hy41/ffn-trace && no "a changed engine was not refused" || echo "refused as it should be (test with a changed engine)"; ./basecheck.sh 3c52a8ff && no "a commit without the base was not refused" || echo "refused as it should be (test without the base)"
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
[ "$(tail -n 1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine sheet.py > checked.ok; tail -n 1 check.log
