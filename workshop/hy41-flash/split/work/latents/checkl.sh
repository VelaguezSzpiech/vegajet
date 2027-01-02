#!/bin/bash
# checkl.sh   CPU checks of the module of hy41_prefill_latents_probe, then the end of the replay; writes checkl.log and, if everything passed, replayl.ok
W=/srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/l64; V=/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod; H=/srv/dev/projects/hy41-flash/split/work/prefill128; cd /srv/dev/projects/hy41-flash/split/work/latents; ok=1; export PYTHONDONTWRITEBYTECODE=1
r() { echo "== $*" | sed "s#$W/##; s#$O/##g"; "$@" 2>&1 | tail -6 | cut -c1-240; [ ${PIPESTATUS[0]} = 0 ] || { ok=0; echo "rc not 0"; }; }
{ date; sha256sum $O/mod/*.hsaco | sed "s#$O/mod/##"; cmp $O/mod/vj_hy41_prefill_attn.hsaco $V/vj_hy41_prefill_attn.hsaco && echo "vj_hy41_prefill_attn: the module of engine_v16" || ok=0
f=$O/mod/vj_hy41_prefill_vals_same.hsaco; r python3 $W/tools/vj_strict_gate.py --max-vgpr 84 $f; r python3 $W/tools/hy41_hazard_check.py $f; r python3 $W/tools/hy41_barrier_check.py $f
for k in window sparse; do /opt/rocm-6.4.1/llvm/bin/llvm-objdump -d --disassemble-symbols=vj_hy41_pre_same_vals_$k $f > $O/$k.isa; r python3 $H/dppcheck.py $O/$k.isa; r python3 $W/tools/hy41_fp_check.py $f:vj_hy41_pre_same_vals_$k $O/mod/vj_hy41_prefill_attn.hsaco:vj_hy41_pre_values_v2; done
(cd $O && sha256sum -c SHA256SUMS) || ok=0
echo "== replay, simulator $(sed -n 2p replayl.log | cut -c1-12)"; grep -E "^(arm|PASS|probe|rc=|early|late)|DECISION|WRONG" replayl.log; grep -E "forwards|backwards" replayl.log | grep -vE "^(early|late)"; grep -q "^PASS hy41_prefill_latents_probe" replayl.log && grep -q "^rc=0" replayl.log || ok=0
[ $(sed -n '3,14p' replayl.log | grep -c ': OK$') = $(wc -l < $O/SHA256SUMS) ] || { ok=0; echo "replay ran another build"; }
[ $O/SHA256SUMS -ot replayl.log ] || ok=0; [ $ok = 1 ] && echo "ALL PASS" || echo "NOT PASSED"; } > checkl.log 2>&1
rm -f replayl.ok; [ "$(tail -1 checkl.log)" = "ALL PASS" ] && sha256sum $O/SHA256SUMS > replayl.ok; tail -1 checkl.log
