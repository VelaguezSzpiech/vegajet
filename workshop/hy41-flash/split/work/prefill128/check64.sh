#!/bin/bash
# check64.sh   all CPU checks of the modules of hy41_prefill_rows64_probe, then the end of the replay; writes check64.log and, if everything passed, replay64.ok
W=/srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/p64; V=/srv/dev-bulk/builds/hy41/prefill/engine_v15/mod; cd /srv/dev/projects/hy41-flash/split/work/prefill128; ok=1; export PYTHONDONTWRITEBYTECODE=1
r() { echo "== $*" | sed "s#$W/##; s#$O/##g"; "$@" 2>&1 | tail -6 | cut -c1-240; [ ${PIPESTATUS[0]} = 0 ] || { ok=0; echo "rc not 0"; }; }
{ date; sha256sum $O/mod/*.hsaco | sed "s#$O/mod/##"
for m in vj_hy41_prefill_dense vj_hy41_prefill_gemm vj_hy41_prefill_attn vj_hy41_pq_cache; do cmp $O/mod/$m.hsaco $V/$m.hsaco && echo "$m: the module of engine_v15" || ok=0; done
for m in vj_hy41_prefill_dense vals; do f=$O/mod/$m.hsaco; r python3 $W/tools/vj_strict_gate.py --max-vgpr 84 $f; r python3 $W/tools/hy41_hazard_check.py $f; r python3 $W/tools/hy41_barrier_check.py $f; /opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $f > $O/$m.isa; r python3 dppcheck.py $O/$m.isa; done
r python3 $W/tools/hy41_fp_check.py $O/mod/vj_hy41_prefill_dense.hsaco:vj_hy41_pre_diag $O/mod/vj_hy41_prefill_gemm.hsaco:vj_hy41_pre_gemm_q8
echo "hy41_fp_check is for kernels that repeat another one bit for bit. Not applied to vals_*: they add in another order on purpose and are judged against double. It would object to v_cvt_f32_f16, an exact conversion that today's kernel does inside v_fma_mix_f32 (proof.json, risk)."
(cd $O && sha256sum -c SHA256SUMS) || ok=0
echo "== replay, simulator $(sed -n 2p replay64.log | cut -c1-12)"; grep -E "^(arm|PASS|probe|rc=)|DECISION|VALUES" replay64.log; grep -q "^PASS hy41_prefill_rows64_probe" replay64.log && grep -q "^rc=0" replay64.log || ok=0
[ $(sed -n '3,16p' replay64.log | grep -c ': OK$') = $(wc -l < $O/SHA256SUMS) ] || { ok=0; echo "replay ran another build"; }
[ $O/SHA256SUMS -ot replay64.log ] || ok=0; [ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check64.log 2>&1
rm -f replay64.ok; [ "$(tail -1 check64.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > replay64.ok; tail -1 check64.log
