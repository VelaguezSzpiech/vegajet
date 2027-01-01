#!/bin/bash
# check.sh   module checks and the end of the replay; writes check.log and, only if everything passed, replay.ok
W=/srv/dev-bulk/builds/hy41/split9/wk; B=/srv/dev-bulk/builds/hy41/plain; O=$B/sums1; P=/srv/dev/projects/hy41-flash/split/work/prefill128; cd /srv/dev/projects/hy41-flash/plain/work/diag2; ok=1; export PYTHONDONTWRITEBYTECODE=1
r() { echo "== $*" | sed "s#$W/##; s#$O/##g"; "$@" 2>&1 | tail -4 | cut -c1-240; [ ${PIPESTATUS[0]} = 0 ] || { ok=0; echo "rc not 0"; }; }
{ date; for m in vj_hy41_prefill_dense vj_hy41_prefill_gemm; do cmp $O/mod/$m.hsaco $B/engine_same1/mod/$m.hsaco && echo "$m: the module of same1920a" || ok=0; done
f=$O/mod/vj_hy41_prefill_diag2.hsaco; r python3 $W/tools/vj_strict_gate.py --max-vgpr 80 $f; r python3 $W/tools/hy41_hazard_check.py $f; r python3 $W/tools/hy41_barrier_check.py $f; /opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $f > $O/diag2.isa; r python3 $P/dppcheck.py $O/diag2.isa
r python3 $W/tools/hy41_fp_check.py $f:vj_hy41_pre_diag_v2 $O/mod/vj_hy41_prefill_dense.hsaco:vj_hy41_pre_diag
(cd $O && sha256sum -c SHA256SUMS) || ok=0
echo "== bits"; grep -hE '^(LAYER|CONTROL)' bits-*.log; [ $(grep -lE '^LAYER .* PASS bits' bits-*.log | wc -l) = 8 ] && ! grep -q "FAIL\|Traceback" bits-*.log || { ok=0; echo "bits not complete"; }
echo "== replay, simulator $(sed -n 2p replay.log | cut -c1-12)"; grep -E "^(arm|PASS|probe|rc=)|DECISION|BLOCK|forwards" replay.log; grep -q "^PASS hy41_prefill_sums_probe" replay.log && grep -q "^rc=0" replay.log || ok=0
[ $(sed -n '3,20p' replay.log | grep -c ': OK$') = $(wc -l < $O/SHA256SUMS) ] && [ $O/SHA256SUMS -ot replay.log ] || { ok=0; echo "replay ran another build"; }
[ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
rm -f replay.ok; [ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > replay.ok; tail -1 check.log
