#!/bin/bash
# check_wide.sh   all CPU checks of the wide reads on one page (check_wide.log); writes replay_wide.ok only if everything passed for exactly this build
R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-wide; O=/srv/dev-bulk/builds/hy41/decode3/wide; T=/srv/dev-bulk/builds/hy41/split9/wk/tools; W=$R/decode3/work/experts64; X=$O/mod/vj_hy41_prefill_wide.hsaco; ok=1; export PYTHONDONTWRITEBYTECODE=1; rm -f $W/replay_wide.ok
r() { echo "== $1"; shift; local o; o=$("$@" 2>&1) || { ok=0; echo "rc not 0"; }; tail -2 <<<"$o" | cut -c1-260; }
{ date; I=/srv/dev/projects/irongate/sim; v=$(cd $I && python3 -B -c "import card; print(card.version())"); echo "simulator $v (computed from its files)"; [ "$v" = d6476e8ccf61 ] || ok=0
for f in emu.cpp card.py isa.py record.py fakekfd.cpp fakehip.inc; do for g in $O/replay_*_??.log; do [ $I/$f -ot $g ] || { ok=0; echo "$f is newer than $(basename $g)"; }; done; done
(cd $O && sha256sum -c SHA256SUMS) || ok=0
cmp $O/mod/vj_hy41_prefill_expert.hsaco /srv/dev-bulk/builds/hy41/prefill/engine_v16/mod/vj_hy41_prefill_expert.hsaco && echo "today's kernels: the module of engine_v16" || ok=0
r "strict gate, 64 registers" python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X; r hazards python3 $T/hy41_hazard_check.py $X; r barriers python3 $T/hy41_barrier_check.py $X
big=$(python3 $S/tools/vj_strict_gate.py --max-vgpr 64 $X | awk '/^vj_/{if($6>m)m=$6}END{print m}'); echo "largest kernel $big bytes, limit 24576 (instruction cache 32768)"; [ "$big" -lt 24576 ] || ok=0
for d in up_iq3s up_iq3xxs up_iq2s up_iq2xxs down_iq3s down_iq3xxs; do for t in 8 4 2 1; do o=$(python3 $S/tools/hy41_fp_check.py $X:vj_hy41_pre_${d}_v9_t$t $O/mod/vj_hy41_prefill_expert.hsaco:vj_hy41_pre_${d}_v7_t$t 2>&1) || { ok=0; echo "$d $t: $o"; }; done; done; echo "rounding instructions compared: 24 kernels"
echo "== emulator, real weights"; tail -1 $O/test_wide.log; grep -q '^PASS wide reads' $O/test_wide.log || ok=0
for l in 20:0u 20:0d 20:6u 20:6d 30:0u 30:0d 3:0u 3:0d 3:6u 3:6d 10:0u 10:0d 10:6u 10:6d 17:0u 17:0d 17:6u 17:6d; do f=$O/replay_${l%:*}_${l#*:}.log; echo "== replay layer ${l%:*}, positions $([[ ${l#*:} = 0* ]] && echo 0..63 || echo 1152..1215)"; grep -E '^(SIMULATED|PASS)' $f | cut -c1-330; grep -q '^PASS hy41_prefill_wide_probe' $f && grep -q '^rc=0' $f && [ "$(grep -c ': OK$' $f)" = "$(wc -l < $O/SHA256SUMS)" ] && [ $O/SHA256SUMS -ot $f ] || { ok=0; echo "replay missing, not passed or of another build"; }; done
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > $W/check_wide.log 2>&1
[ "$(tail -1 $W/check_wide.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > $W/replay_wide.ok; tail -1 $W/check_wide.log
