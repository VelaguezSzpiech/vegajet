#!/bin/bash
# check.sh   all CPU checks of the new kernels, then the end of the replay; writes check.log and, if everything passed, replay.ok
W=/srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/p128; cd /srv/dev/projects/hy41-flash/split/work/prefill128; ok=1; export PYTHONDONTWRITEBYTECODE=1
r() { echo "== $*" | sed "s#$W/##; s#$O/##g"; "$@" 2>&1 | tail -${T:-6} | cut -c1-240; [ ${PIPESTATUS[0]} = 0 ] || { ok=0; echo "rc not 0"; }; }
{ date; r python3 $W/tools/vj_strict_gate.py --max-vgpr 84 $O/mod/j3.hsaco; r python3 $W/tools/vj_strict_gate.py --max-vgpr 84 $O/mod/c3.hsaco; r python3 $W/tools/hy41_hazard_check.py $O/mod/j3.hsaco $O/mod/c3.hsaco; r python3 $W/tools/hy41_barrier_check.py $O/mod/j3.hsaco; r python3 $W/tools/hy41_barrier_check.py $O/mod/c3.hsaco; r python3 dppcheck.py $O/j3.isa
/opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $O/mod/j3.hsaco | cmp - $O/j3.isa >/dev/null 2>&1 || { /opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $O/mod/j3.hsaco | tail -n +3 | cmp - <(tail -n +3 $O/j3.isa) && echo "isa file belongs to the module"; }
for k in vj_hy41_pre_diag vj_hy41_pre_diag_lds; do r python3 $W/tools/hy41_fp_check.py $O/mod/j3.hsaco:$k $O/mod/vj_hy41_prefill_gemm.hsaco:vj_hy41_pre_gemm_q8; done
for k in vj_c_wrong_stored vj_c_wrong_none; do n=$(/opt/rocm-6.4.1/llvm/bin/llvm-objdump -d --disassemble-symbols=$k $O/mod/c3.hsaco | grep -c v_fmac_f32); m=$(/opt/rocm-6.4.1/llvm/bin/llvm-objdump -d --disassemble-symbols=vj_hy41_pre_gemm_f32 $O/mod/vj_hy41_prefill_gemm.hsaco | grep -c v_fmac_f32); echo "$k: $n multiply-adds, today $m"; [ $n = $m ] || ok=0; done
(cd $O && sha256sum -c SHA256SUMS) || ok=0
echo "== replay, simulator $(sed -n 2p replay.log | cut -c1-12)"; grep -E "^(arm|PASS|probe|rc=)" replay.log; grep -q "^PASS hy41_prefill_diag_probe" replay.log && grep -q "^rc=0" replay.log || ok=0; for f in diag_probe layer30.bin j3 c3 vj_hy41_prefill_gemm vj_kfd_base; do grep -q "$f.*: OK" replay.log || ok=0; done
[ $O/SHA256SUMS -ot replay.log ] || ok=0; [ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > check.log 2>&1
rm -f replay.ok; [ "$(tail -1 check.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > replay.ok; tail -1 check.log
