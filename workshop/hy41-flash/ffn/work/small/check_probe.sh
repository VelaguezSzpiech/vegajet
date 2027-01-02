#!/bin/bash
# check_probe.sh   all CPU checks of the four small launches on one page (check_probe.log); probe.ok only if everything passed for exactly this build
R=/srv/dev/projects/hy41-flash; W=$R/ffn/work/small; B=/srv/dev-bulk/builds/hy41/ffn/smallw; S=/srv/dev-bulk/builds/hy41/ffn/small; O=$B/probe; X=$O/mod/vj_hy41_prefill_small.hsaco; ok=1; export PYTHONDONTWRITEBYTECODE=1; rm -f $W/probe.ok
no() { ok=0; echo "NOT OK: $*"; }
{ date; git -C $S diff --quiet $(cat $O/COMMIT) -- core ops tools/hy41_prefill_small_probe.cpp && echo "source: commit $(cat $O/COMMIT)" || no "source differs from the commit"; (cd $O && sha256sum -c --quiet SHA256SUMS) && echo "sums fit" || no sums
for m in attn step moe; do cmp $O/mod/vj_hy41_prefill_$m.hsaco /srv/dev-bulk/builds/hy41/decode3/engine_trace1/mod/vj_hy41_prefill_$m.hsaco || no $m; done; echo "today's kernels: the modules of the traced engine"
python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X; [ "$(python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X | grep -c 'PASS(')" = 4 ] || no gate
for t in hazard barrier; do python3 /srv/dev-bulk/builds/hy41/split9/wk/tools/hy41_${t}_check.py $X > /dev/null 2>&1 && echo "$t check: PASS" || no $t; done
I=/srv/dev/projects/irongate/sim; v=$(cd $I && python3 -B -c "import card; print(card.version())"); echo "simulator $v (computed from its files)"; [ "$v" = d6476e8ccf61 ] || no "simulator version"
for f in emu.cpp card.py isa.py record.py fakekfd.cpp fakehip.inc; do for g in $B/cases.log $B/time.log; do [ $I/$f -ot $g ] || no "$f is newer than $(basename $g)"; done; done
for l in cases time; do echo "== replay $l"; grep -E '^(SIMULATED|PASS|address)' $B/$l.log; grep -q '^PASS hy41_prefill_small_probe' $B/$l.log && grep -q '^rc=0' $B/$l.log && [ "$(grep -c ': OK$' $B/$l.log)" = "$(wc -l < $O/SHA256SUMS)" ] && [ $B/$l.log -nt $O/small_probe ] && ! grep -q 'FAILED$' $B/$l.log || no "replay $l"; done
echo "== planted errors"; cat $B/plants.log; grep -q '^PLANTS PASS' $B/plants.log && [ $B/plants.log -nt $O/SHA256SUMS ] || no plants
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > $W/check_probe.log 2>&1
[ "$(tail -1 $W/check_probe.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > $W/probe.ok; tail -1 $W/check_probe.log
