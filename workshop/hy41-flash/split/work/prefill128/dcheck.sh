#!/bin/bash
# dcheck.sh   module with the joined launch: recipe of the engine, all gates
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; N=$O/vj_hy41_prefill_dense.hsaco; W=/srv/dev-bulk/builds/hy41/split9; T=/opt/rocm-6.4.1/llvm/bin; L=/srv/dev-bulk/builds/hy41/prefill/engine_v15/mod/vj_hy41_prefill_gemm.hsaco; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1
echo "source hash gemm (must be the one of kLimitSource), dense: $($R/light.sh timeout 100 python3 $R/split/work/prefill128/dmod.py $N)"; $T/llvm-readelf --notes $N | grep -E '\.name: +vj|vgpr_count|gpr_spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' ' | sed 's/\.name/\n.name/g'; echo
python3 $W/pw/tools/vj_strict_gate.py --max-vgpr 84 $N | grep vj_ | cut -c1-120; python3 $W/wk/tools/hy41_hazard_check.py $N | tail -1; python3 $W/wk/tools/hy41_barrier_check.py $N | tail -1; $T/llvm-objdump -d --disassemble-symbols=vj_hy41_pre_diag $N > $O/diag.isa; python3 $R/split/work/prefill128/dppcheck.py $O/diag.isa
python3 $W/wk/tools/hy41_fp_check.py $N:vj_hy41_pre_diag $L:vj_hy41_pre_gemm_q8 | tail -1
