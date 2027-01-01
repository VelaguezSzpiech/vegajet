cd "$(dirname "$0")"; sed 's/swiglu(lds.y\[0\]\[id\], lds.y\[1\]\[id\], a.clamp)/DBG/; s/c < 5u/c < RND/' q1_rows.hip > q1_dbg.hip
while [ -n "$1" ]; do ./hc.sh opus/q1_dbg.hip opus/q1_dbg "-DDBG=$1" -DRND=$2 2>&1 | grep error; rm -f sim/dbg.bin; OUT=$PWD/sim/dbg.bin SIM_WORKERS=2 python3 simb75/record.py --out sim/dbg.jsonl -- ./q1_probe q1_dbg.hsaco vj_ds41_iq1m_gu_rows_f32_q1_0 1 1 1024 fix/L4.bin 2>&1 | grep -iE "fail|error"; python3 -c "
import numpy as np
a=np.fromfile('sim/dbg.bin','f4')[:256]; print('$1 $2',a[:4],a[16],a[0:256:16])"; shift 2; done; echo DONE
