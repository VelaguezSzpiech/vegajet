#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all cpu.cpp -o cpu
./cpu | tee cpu.log
python3 -B - <<'PY'
import re
s=open('row.isa').read()
assert re.findall(r'ds_swizzle_b32.*SWAP,(\d+)',s)==list('16 8 4 2 1 8 4 2 1'.split())
assert s.count('buffer_wbinvl1_vol')>=2
assert len(re.findall(r'global_load_dword .*offset:3072 glc slc',s))==2
assert len(re.findall(r'global_store_dword .*offset:3072 glc slc',s))==2
assert 'PASS' in open('row.gate').read()
print("PASS ISA swaps, scale VMEM, cache invalidations and strict gate")
PY
