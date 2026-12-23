#!/bin/bash
# Offline build + strict gate for the three DS41 prefill kernels (Q8 GEMM, Flash-MLA, grouped Q3/W4 MoE).
#   - TheRock 7.12, --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm
#   - unbundles each bundle to hsaco/, runs tools/vj_strict_gate.py --skip-manifest --max-vgpr 64
#   - scans the disassembly for s_bfe_i64 / bare buffer_wbinvl1 / flat ops
# Strictly offline: no gpuq, no /dev/kfd.
set -uo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
R=${VJ_THEROCK:-${VEGAJET_ROCM_PATH:-/opt/therock-7.12}}
L=$R/lib/llvm/bin
OBJDUMP=$L/llvm-objdump
mkdir -p "$W/hsaco" "$W/logs" "$W/build"
RC=0
declare -a SRC_UNITS=(
  "vj_prefill_gemm_q8|ops/kernels/vj_prefill_gemm_q8.hip"
  "vj_mla_flash_prefill|ops/kernels/vj_mla_flash_prefill.hip"
  "vj_prefill_moe_q3_grouped|ops/kernels/vj_prefill_moe_q3_grouped.hip"
)
for unit in "${SRC_UNITS[@]}"; do
  N=${unit%%|*}; SRC=${unit##*|}
  B=$W/build/$N; mkdir -p "$B"
  export TMPDIR="$B" XDG_CACHE_HOME="$B"
  echo "=== build $N ($SRC)"
  "$R/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm \
    -I "$W/ops/kernels" -I "$W" -o "$B/$N.bundle" "$W/$SRC" \
    > "$W/logs/${N}_compile.log" 2>&1 || { echo "COMPILE FAILED $N"; cat "$W/logs/${N}_compile.log"; RC=1; continue; }
  "$L/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$B/$N.bundle" --output="$W/hsaco/$N.hsaco" --unbundle || { echo "UNBUNDLE FAILED $N"; RC=1; continue; }
  rm -f "$B/$N.bundle"
  "$OBJDUMP" -d --mcpu=gfx906 "$W/hsaco/$N.hsaco" > "$B/$N.isa"
  echo "  s_bfe_i64=$(grep -c 's_bfe_i64' "$B/$N.isa") bare_buffer_wbinvl1=$(grep -cE 'buffer_wbinvl1(\s|$)' "$B/$N.isa") buffer_wbinvl1_vol=$(grep -c 'buffer_wbinvl1_vol' "$B/$N.isa") flat=$(grep -cE 'flat_(load|store|atomic)' "$B/$N.isa")" | tee "$W/logs/${N}_isa_scan.log"
done
echo "=== strict gate (all staged sources + objects)"
PATH="$L:$PATH" python3 "$W/tools/vj_strict_gate.py" --skip-manifest --max-vgpr 64 \
  --src "$W/ops/kernels/vj_prefill_gemm_q8.hip" --src "$W/ops/kernels/vj_prefill_gemm_abi.hpp" \
  --src "$W/ops/kernels/vj_mla_flash_prefill.hip" \
  --src "$W/ops/kernels/vj_mla_attn_common.hpp" --src "$W/ops/kernels/vj_mla_attn_abi.hpp" \
  --src "$W/ops/kernels/vj_prefill_moe_q3_grouped.hip" --src "$W/ops/kernels/vj_moe_q3_grouped_abi.hpp" \
  "$W/hsaco/vj_prefill_gemm_q8.hsaco" "$W/hsaco/vj_mla_splitkv.hsaco" \
  "$W/hsaco/vj_mla_flash_prefill.hsaco" "$W/hsaco/vj_prefill_moe_q3_grouped.hsaco" \
  2>&1 | tee "$W/logs/gate_all.log"
GRC=${PIPESTATUS[0]}
[ "$GRC" -eq 0 ] || RC=1
echo "gate_rc=$GRC"
# hard checks the vendored gate does not perform yet (s_bfe_i64, bare buffer_wbinvl1)
for unit in "${SRC_UNITS[@]}"; do
  N=${unit%%|*}; ISA=$W/build/$N/$N.isa
  bfe=$(grep -c 's_bfe_i64' "$ISA" || true)
  bare=$(grep -cE 'buffer_wbinvl1(\s|$)' "$ISA" || true)
  if [ "$bfe" -ne 0 ] || [ "$bare" -ne 0 ]; then
    echo "FAIL $N: s_bfe_i64=$bfe bare_buffer_wbinvl1=$bare"; RC=1
  fi
done
echo "ALL OFFline build+gate rc=$RC"
exit $RC
