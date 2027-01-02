cd "$(dirname "$0")"; for l in 4 20; do FLAT=1 OUT=$PWD/sim/qf.bin SIM_WORKERS=2 SIM_MEM_GB=3 python3 simb75/record.py --summary sim/q1_flat_$l.json --out sim/qf.jsonl -- ./q1_probe2 q1_flat.hsaco vj_ds41_iq1m_gu_flat_f32_q1_0 24 36 256 fix/L$l.bin 2>&1 | grep -iE "fail|error"
OUT=$PWD/sim/qn.bin SIM_WORKERS=2 SIM_MEM_GB=3 python3 simb75/record.py --summary sim/q1_rows_$l.json --out sim/qf.jsonl -- ./q1_probe2 q1b.hsaco vj_ds41_iq1m_gu_rows_f32_q1_0 999 1 1024 fix/L$l.bin 2>&1 | grep -iE "fail|error"
cmp sim/qf.bin sim/qn.bin && echo "PASS real=1 bitEq=1 layer=$l gu_flat = gu_rows Q1_0 rows=6"; done; python3 -c "
import json
for l in (4,20): print(l,[json.load(open(f'sim/q1_{n}_{l}.json'))['kernels'] for n in ('flat','rows')])"; echo DONE
