#!/bin/bash
# V5 qualification from fresh emulator logs, plus a new address sweep. See NOTES.md.
# Intentionally supports only the size actually tested. No implicit clearance for larger batches.
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 && $1 == 64 ]] || { echo 'v5 requires proof.sh 64'; exit 2; }
O=/srv/dev-bulk/builds/hy41/prefill/v5
S=$(realpath ../src)
K=$S/ops/kernels/vj_hy41_prefill
H=$S/core/hy41_prefill.hpp
R=$S/tools/hy41_prefill
T=$S/tests/test_hy41_prefill
E=$S/tests/hy41_emu/hip/hip_runtime.h
rm -f proof-64.ok
fresh() {
  local b=$1; shift
  [[ -s $b ]] || { echo "missing $b"; exit 1; }
  for s; do [[ -s $s && $b -nt $s ]] || { echo "$b not newer than $s"; exit 1; }; done
}
for name in attn gemm expert moe; do
  fresh "$O/vj_hy41_prefill_$name.hsaco" "${K}_$name.hip" "${K}_common.hiph"
done
common=("${K}_common.hiph" "$E" "$S/core/hy41_layout.hpp")
iq=("${K}_expert.hip" "${K}_gemm.hip" "${R}_ref.hpp" "$S/core/hy41_prefill_tables.hpp" "$S/core/hy41_iq_grids.hpp")
fresh "$O/emu" "${T}_emu.cpp" "${common[@]}" "${iq[@]}"
fresh "$O/blocks" "${T}_blocks.cpp" "${common[@]}" "${iq[@]}"
fresh "$O/ffn_guard" "${T}_ffn_emu.cpp" "${common[@]}" "${iq[@]}" "${K}_moe.hip" "$H" "${R}_ffn_ref.hpp"
fresh "$O/attn_emu" "${T}_attn_emu.cpp" "${common[@]}" "${K}_gemm.hip" "${K}_attn.hip" "$H" "${R}_attn_ref.hpp"
fresh "$O/moe_emu" "${T}_moe_emu.cpp" "$E" "${K}_moe.hip"
fresh emu5.log "$O/emu"; fresh blocks5.log "$O/blocks"; fresh attn5c.log "$O/attn_emu"; fresh ffn5c.log "$O/ffn_guard"; fresh moe5b.log "$O/moe_emu"
logs=(emu5.log blocks5.log attn5c.log ffn5c.log moe5b.log)
if grep -E 'FAIL|WRONG|ERROR|error|Killed|Terminated' "${logs[@]}"; then exit 1; fi
grep -q '^PASS: 201 shapes, 0 wrong' emu5.log
for L in 30 15 2; do grep -q "^PASS FFN layer $L, 64 tokens" ffn5c.log; done
for F in 8 16 23; do grep -q "^PASS real format $F:" blocks5.log; done
for case in '480..543, 2' '992..1055, 3' '0..63, 3' '1984..2047, 2' '5120..5183, 22' '1984..2047, 11' '0..63, 11'; do
  grep -F "positions $case heads" attn5c.log | grep -E '^PASS .*of 36864, outside FP16 interval 0$'
done
grep -q '^PASS router, plan, gather, combine' moe5b.log
[[ $(grep -c '^ok N 64 ' moe5b.log) == 3 ]]
python3 -I "${R}_objects.py" /opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf "$O" >objects5.log
../../light.sh env ASAN_OPTIONS=quarantine_size_mb=16 "$O/emu" 64 >proof-64.log 2>&1
grep '^PASS addresses for 64 tokens: 59 cases' proof-64.log
for log in "${logs[@]}" objects5.log; do grep '^PASS' "$log" >>proof-64.log; done
sha256sum "$O"/*.hsaco "$O/emu" "$O/attn_emu" "$O/moe_emu" "$O/ffn_guard" "$O/blocks" "${common[@]}" "${iq[@]}" "${K}_attn.hip" "${K}_moe.hip" "$H" "${R}_"*ref.hpp "${T}"*.cpp "${R}_objects.py" "$PWD/proof-64.log" "$PWD/objects5.log" >proof-64.tmp
mv proof-64.tmp proof-64.ok
sha256sum -c --quiet proof-64.ok
