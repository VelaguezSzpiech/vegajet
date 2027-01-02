#!/bin/bash
set -eu
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 TMPDIR=$PWD
root=$(dirname "$PWD")
exec 9<../locks/compile_slot0.lock 8<../compile_0.lock 7<../locks/compile_0.lock
flock 9; flock 8; flock 7
python3 generate.py
for n in "$@"; do
  rc=0
  "$root/fast_lab/compile_hsaco.sh" "$PWD/$n.hip" "$PWD/$n.hsaco" --max-vgpr 40 -- -DVJ_VERIFY_PMC -mllvm -disable-machine-licm > "$n.log" 2>&1 || rc=$?
  python3 "$root/repo/tools/vj_strict_gate.py" --max-vgpr 40 --max-lds 16384 --kernarg-map abi.map "$PWD/$n.hsaco" >> "$n.log" 2>&1 || rc=$?
  tail -18 "$n.log"
  echo "$n rc=$rc"
  readelf -SW "$n.hsaco" |grep .text
  /srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump -d "$n.hsaco" > "$n.isa"
  grep -E 'v_mul_lo_u32|s_bfe_i64|\bflat_' "$n.isa" || :
  if ((rc)); then exit "$rc"; fi
done
