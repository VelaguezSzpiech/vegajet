#!/bin/bash
set -euo pipefail
R=$1; T=$2; B=$3
cp tmp/split_hdr_bak.hpp stage/ops/kernels/vj_ds41_verify_ar_post_split.hpp
python3 - "$R" "$T" "$B" <<'PY'
import sys, re
from pathlib import Path
R,T,B = sys.argv[1:4]
h = Path('stage/ops/kernels/vj_ds41_verify_ar_post_split.hpp')
s = h.read_text()
s = re.sub(r'kPmcRows = [^\n]+', f'kPmcRows = {R}u, kPmcToks = {T}u, kPmcBatch = {B}u, kPmcX2Batch = 5u;', s)
h.write_text(s)
PY
./build_one.sh vj_ds41_verify_pmc_hc6 stage/ops/kernels/vj_ds41_verify_hc_collapse_v2.hip tmp/out -DVJ_VERIFY_PMC -mllvm -disable-machine-licm >/dev/null 2>&1
echo -n "R=$R T=$T B=$B : "
bash gate.sh tmp/out/vj_ds41_verify_pmc_hc6.hsaco 2>&1 | grep -E "vj_verify_pmc_" | tr '\n' ' '; echo
