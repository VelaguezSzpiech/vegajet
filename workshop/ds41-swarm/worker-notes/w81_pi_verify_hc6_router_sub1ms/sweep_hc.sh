#!/bin/bash
# usage: sweep_hc.sh R T UDOT UX2
set -euo pipefail
R=$1; T=$2; UD=$3; UX=$4
python3 - "$R" "$T" "$UD" "$UX" <<'PY'
import sys, re
from pathlib import Path
R,T,UD,UX = sys.argv[1:5]
h = Path('stage/ops/kernels/vj_ds41_verify_ar_post_split.hpp')
s = h.read_text()
s = re.sub(r'kPmcRows = \d+u, kPmcToks = \d+u', f'kPmcRows = {R}u, kPmcToks = {T}u', s)
h.write_text(s)
k = Path('stage/ops/kernels/vj_ds41_verify_hc_collapse_v2.hip')
t = k.read_text()
t = t.replace('%UDOT%', UD).replace('%UX2%', UX)
k.write_text(t)
PY
./build_one.sh vj_ds41_verify_pmc_hc6 stage/ops/kernels/vj_ds41_verify_hc_collapse_v2.hip tmp/out -DVJ_VERIFY_PMC -mllvm -disable-machine-licm >/dev/null 2>&1
echo -n "R=$R T=$T UD=$UD UX=$UX : "
bash gate.sh tmp/out/vj_ds41_verify_pmc_hc6.hsaco 2>&1 | grep -E "vj_verify_pmc_" | tr '\n' ' '; echo
python3 - "$R" "$T" "$UD" "$UX" <<'PY'
# restore placeholders
import sys, re
from pathlib import Path
k = Path('stage/ops/kernels/vj_ds41_verify_hc_collapse_v2.hip')
t = k.read_text()
UD,UX=sys.argv[3],sys.argv[4]
t = t.replace('#pragma unroll '+UD+'\n        for (unsigned off = 0; off < H; off += 1024u) {\n            F4 x[T], w[R];', '#pragma unroll %UDOT%\n        for (unsigned off = 0; off < H; off += 1024u) {\n            F4 x[T], w[R];')
t = t.replace('#pragma unroll '+UX+'\n        for (unsigned off = 0; off < H; off += 1024u) {\n#pragma unroll\n            for (unsigned t = 0; t < T; ++t) {\n                const unsigned mt', '#pragma unroll %UX2%\n        for (unsigned off = 0; off < H; off += 1024u) {\n#pragma unroll\n            for (unsigned t = 0; t < T; ++t) {\n                const unsigned mt')
k.write_text(t)
PY
