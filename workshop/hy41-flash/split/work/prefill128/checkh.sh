#!/bin/bash
# checkh.sh   CPU checks of the modules of hy41_prefill_heads_probe, then the end of the replay; writes checkh.log and, if everything passed, replayh.ok
W=/srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/h64; V=/srv/dev-bulk/builds/hy41/prefill/engine_v15/mod; cd /srv/dev/projects/hy41-flash/split/work/prefill128; ok=1; export PYTHONDONTWRITEBYTECODE=1
r() { echo "== $*" | sed "s#$W/##; s#$O/##g"; "$@" 2>&1 | tail -6 | cut -c1-240; [ ${PIPESTATUS[0]} = 0 ] || { ok=0; echo "rc not 0"; }; }
{ date; sha256sum $O/mod/*.hsaco | sed "s#$O/mod/##"
for m in vj_hy41_prefill_dense vj_hy41_prefill_gemm; do cmp $O/mod/$m.hsaco $V/$m.hsaco && echo "$m: the module of engine_v15" || ok=0; cmp $O/mod/$m.hsaco /srv/dev-bulk/builds/hy41/split9/p64/mod/$m.hsaco && echo "$m: the module of rows64a" || ok=0; done
f=$O/mod/vj_hy41_prefill_dense.hsaco; r python3 $W/tools/vj_strict_gate.py --max-vgpr 84 $f; r python3 $W/tools/hy41_hazard_check.py $f; r python3 $W/tools/hy41_barrier_check.py $f; /opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $f > $O/dense.isa; r python3 dppcheck.py $O/dense.isa
r python3 $W/tools/hy41_fp_check.py $f:vj_hy41_pre_diag $O/mod/vj_hy41_prefill_gemm.hsaco:vj_hy41_pre_gemm_q8
(cd $O && sha256sum -c SHA256SUMS) || ok=0
echo "== replay, simulator $(sed -n 2p replayh.log | cut -c1-12)"; grep -E "^(arm|PASS|probe|rc=)|DECISION|BLOCK|^  " replayh.log; grep -q "^PASS hy41_prefill_heads_probe" replayh.log && grep -q "^rc=0" replayh.log || ok=0
[ $(sed -n '3,14p' replayh.log | grep -c ': OK$') = $(wc -l < $O/SHA256SUMS) ] || { ok=0; echo "replay ran another build"; }
[ $O/SHA256SUMS -ot replayh.log ] || ok=0; [ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > checkh.log 2>&1
rm -f replayh.ok; [ "$(tail -1 checkh.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > replayh.ok; tail -1 checkh.log
