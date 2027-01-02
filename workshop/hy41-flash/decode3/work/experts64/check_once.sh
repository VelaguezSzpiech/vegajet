#!/bin/bash
# check_once.sh   all CPU checks of the one launch on one page (check_once.log); writes replay_once.ok only if everything passed for exactly this build
R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-one; O=/srv/dev-bulk/builds/hy41/decode3/once; T=/srv/dev-bulk/builds/hy41/split9/wk/tools; W=$R/decode3/work/experts64; X=$O/mod/vj_hy41_prefill_one.hsaco; ok=1; export PYTHONDONTWRITEBYTECODE=1; rm -f $W/replay_once.ok
r() { echo "== $1"; shift; local o; o=$("$@" 2>&1) || { ok=0; echo "rc not 0"; }; tail -2 <<<"$o" | cut -c1-260; }
{ date; I=/srv/dev/projects/irongate/sim; v=$(cd $I && python3 -B -c "import card; print(card.version())"); echo "simulator $v (computed from its files)"; [ "$v" = d6476e8ccf61 ] || ok=0
for f in emu.cpp card.py isa.py record.py fakekfd.cpp fakehip.inc; do for g in $O/replay_*_*.log; do [ $I/$f -ot $g ] || { ok=0; echo "$f is newer than $(basename $g)"; }; done; done
(cd $O && sha256sum -c SHA256SUMS) || ok=0
cmp $O/mod/vj_hy41_prefill_expert.hsaco /srv/dev-bulk/builds/hy41/prefill/engine_v18/mod/vj_hy41_prefill_expert.hsaco && echo "today's kernels: the module of engine_v18" || ok=0
r "strict gate, 64 registers" python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X; r hazards python3 $T/hy41_hazard_check.py $X; r barriers python3 $T/hy41_barrier_check.py $X
big=$(python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X | awk '/^vj_/{if($6>m)m=$6}END{print m}'); echo "largest kernel $big bytes, limit 24576 (instruction cache 32768)"; [ "$big" -lt 24576 ] || ok=0
cmp $O/mod/vj_hy41_prefill_wide.hsaco /srv/dev-bulk/builds/hy41/decode3/engine_wide1/mod/vj_hy41_prefill_wide.hsaco && echo "wide kernels: the module of wen1920b" || ok=0; git -C $S diff --quiet HEAD && echo "source committed: $(git -C $S rev-parse --short HEAD)" || ok=0
for d in up_iq4xs:7 up_iq3s:9 up_iq3xxs:9 up_iq2s:9 up_iq2xxs:9 down_iq4xs:7 down_iq3s:9 down_iq3xxs:9; do v=${d#*:}; k=${d%:*}; m=$([ $v = 7 ] && echo expert || echo wide); n=$([[ $k == *iq4xs ]] && echo one || echo once); python3 $S/tools/hy41_fp_check.py $X:vj_hy41_pre_${k}_$n $O/mod/vj_hy41_prefill_$m.hsaco:vj_hy41_pre_${k}_v${v}_t8 > /dev/null 2>&1 || { ok=0; echo "rounding check: $k"; }; done; echo "rounding instructions: 8 kernels compared with the approved ones"
echo "== lines of weights, one launch against the approved four, limit 1.05"; python3 -B $W/lines_once.py || ok=0
echo "== emulator, real weights"; tail -n 1 $O/test_one.log; grep -q '^PASS one launch' $O/test_one.log && [ $O/test_one -nt $S/ops/kernels/vj_hy41_prefill_one.hip ] || ok=0
for l in 20:0u 30:0u 20:0d 30:0d 10:0u 10:0d 3:0u 3:0d 17:0u 17:0d 20:6u 20:6d 30:6u 30:6d 20:eu0 20:eu1 20:eu2 20:eu3 20:eu4 30:ed0 30:ed1 30:ed2 30:ed3 30:ed4; do f=$O/replay_${l%:*}_${l#*:}.log; echo "== replay layer ${l%:*}, ${l#*:}"; grep -E '^(SIMULATED|CASE|PASS)' $f | cut -c1-330; grep -q '^PASS hy41_prefill_one_probe' $f && grep -q '^rc=0' $f && [ "$(grep -c ': OK$' $f)" = "$(wc -l < $O/SHA256SUMS)" ] && [ $O/SHA256SUMS -ot $f ] || { ok=0; echo "replay missing, not passed or of another build"; }; done
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > $W/check_once.log 2>&1
[ "$(tail -1 $W/check_once.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > $W/replay_once.ok; tail -1 $W/check_once.log
