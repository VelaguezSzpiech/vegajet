#!/bin/bash
# check_trace.sh   CPU checks of the traced engine; checked.ok only if everything passed for exactly this build
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/decode3/w-wen; O=/srv/dev-bulk/builds/hy41/decode3/engine_trace1; ok=1; export PYTHONDONTWRITEBYTECODE=1; cd $W; no() { ok=0; echo "NOT OK: $*"; }
{ date; git -C $S diff --quiet HEAD || no "source not committed"; [ "$(cat $O/COMMIT)" = "$(git -C $S rev-parse HEAD)" ] || no "build of another commit"
[ $O/obj/hy41_prefill_engine.o -nt $S/tools/hy41_prefill_engine.cpp ] || no "source newer than the build"
python3 modcheck.py check $S $O/mod || no modules; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || no sums
k=0; for m in /srv/dev-bulk/builds/hy41/decode3/engine_wide1/mod/*.hsaco; do cmp -s $m $O/mod/$(basename $m) && k=$((k+1)) || no $(basename $m); done; echo "$k modules byte-equal to those of wen1920b"
[ "$(python3 /srv/dev/projects/hy41-flash/prefill/work/decode_stamp.py $S)" = 0875ce182ba98bf5 ] && echo "decode stamp as before" || no "decode stamp"
grep -q 'DRY PASS' dry.log && [ dry.log -nt $O/hy41_prefill_engine ] && [ dry/trace.txt -nt $O/hy41_prefill_engine ] || no "dry run"
[ "$(grep -c '^rc=0' replay.log)" = 1 ] && [ replay.log -nt $O/replay ] && ! grep -qE 'FATAL|FAIL' replay.log && grep -q '2 kinds$' replay.log && echo "replay: rc=0, $(grep -o 'launches seen.*' replay.log)" || no replay
T=$O/dump-dry/trace.txt; python3 -I - $T <<'P' || no "trace of the replay"
import sys, collections
c = collections.Counter(l.split()[0] + (l.split()[1] if l[0] == 'B' else '') for l in open(sys.argv[1])); print('trace of the replay, 4 batches:', dict(c)); assert (c['B0'], c['B1'], c['B2'], c['E']) == (4, 4, 4, 164) and c['L'] > 3 * 4 * 1600
P
python3 synth.py dry/trace.txt $O/syn.txt && python3 sheet.py $O/syn.txt dry/trace.txt > synth.log && echo "sheet on a made-up trace: blocks add up" || no sheet
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
rm -f checked.ok; [ "$(tail -n 1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS.engine > checked.ok; tail -n 1 check.log
