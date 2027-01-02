#!/bin/bash
# Build the whole 42-layer batched prefill KFD engine (v6 attn + v7 FFN + decode-after-prefill) and all 7 .hsaco modules into /srv/dev-bulk/builds/hy41/pq/engine_pq.
# CPU only; uses light.sh/heavy.sh locks. Usage: ./build_engine.sh [kernels|gates|engine|dry|all]
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd)
S=$(realpath "$W/../src")
O=${O:-/srv/dev-bulk/builds/hy41/pq/engine_pq}
R=/srv/dev/projects/hy41-flash
ROCM=/opt/rocm-6.4.1
L=$ROCM/lib/llvm/bin
mkdir -p "$O/mod" "$O/obj"

do_kernels() {
  for k in prefill_gemm prefill_expert prefill_moe prefill_attn prefill_step pq_gemm pq_expert pq_cache; do
    echo "=== build vj_hy41_$k ==="
    O="$O/mod" S="$S" /srv/dev/projects/hy41-flash/prefill/work/build.sh "ops/kernels/vj_hy41_$k.hip"
    rm -f "$O/mod/vj_hy41_$k.bundle"
  done
  for k in vj_kfd_base vj_hy41_step; do
    echo "=== build $k ==="
    local COMP=$ROCM
    local CL=$L
    if [ "$k" = "vj_hy41_step" ] && [ -x /srv/dev/opt/therock-7.12/bin/hipcc ]; then
      COMP=/srv/dev/opt/therock-7.12
      CL=/srv/dev/opt/therock-7.12/lib/llvm/bin
    fi
    "$R/light.sh" bash -c "set -e; cd '$S'
      $COMP/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -x hip ops/kernels/$k.hip -o '$O/mod/$k.bundle'
      $CL/clang-offload-bundler --type=o --unbundle --input='$O/mod/$k.bundle' --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output='$O/mod/$k.hsaco'
      rm -f '$O/mod/$k.bundle'"
  done
  echo "=== strict ISA gate (prefill + decode step modules) ==="
  for k in prefill_gemm prefill_expert prefill_moe prefill_attn prefill_step pq_gemm pq_expert pq_cache; do
    python3 -B "$S/tools/vj_strict_gate.py" --max-vgpr 64 "$O/mod/vj_hy41_$k.hsaco"
  done
  python3 -B "$S/tools/vj_strict_gate.py" --max-vgpr 64 "$O/mod/vj_hy41_step.hsaco"
  echo "=== verify load-before-peer-store ISA in vj_hy41_pre_ex_tx ==="
  "$L/llvm-objdump" -d --disassemble-symbols=vj_hy41_pre_ex_tx "$O/mod/vj_hy41_prefill_step.hsaco" > "$W/ex_tx_isa.log"
  python3 -B -c '
import sys
lines = open(sys.argv[1]).read().splitlines()
seen_store = False
stores = 0
for ln in lines:
    if "global_store_dwordx4" in ln:
        seen_store = True
        stores += 1
    elif seen_store and ("global_load" in ln or "s_load" in ln):
        print("FAIL load after peer store:", ln); sys.exit(1)
assert stores == 2, f"expected 2 peer stores, got {stores}"
print(f"PASS vj_hy41_pre_ex_tx ISA: {stores} peer stores, 0 loads after first peer store")
' "$W/ex_tx_isa.log"
  echo "=== descriptor & denorm mode check ==="
  python3 -I "$S/tools/hy41_prefill_objects.py" "$L/llvm-readelf" "$O/mod" >"$W/objects_v7.log"
  grep -v '^PASS' "$W/objects_v7.log" && exit 1 || true
  echo "PASS all $(wc -l <"$W/objects_v7.log") prefill descriptors (mode 0xf0, 0 spills, <24576 B)"
  (cd "$O/mod"; for f in *.hsaco; do echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c %s "$f") $f"; done > SHA256SUMS)
}

do_gates() {
  echo "=== generate hsaco_gates.inc ==="
  "$R/light.sh" cmake -S "$S" -B "$O/cmake" -DVEGAJET_CPU_ONLY=ON | tail -n 3
}

do_engine() {
  echo "=== compile hy41_prefill_engine ==="
  [ -s "$O/cmake/generated/hsaco_gates.inc" ] || do_gates
  "$R/light.sh" g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -I"$S" -I"$O/cmake/generated" -I"$S/include" -I/usr/include/libdrm -c "$S/tools/hy41_prefill_engine.cpp" -o "$O/obj/hy41_prefill_engine.o"
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do
    if [ ! -f "$O/obj/$f.o" ] || [ "$S/core/$f.cpp" -nt "$O/obj/$f.o" ] || [ "$O/cmake/generated/hsaco_gates.inc" -nt "$O/obj/$f.o" ]; then
      "$R/light.sh" g++ -std=c++20 -O2 -w -I"$S" -I"$O/cmake/generated" -I"$S/include" -I/usr/include/libdrm -c "$S/core/$f.cpp" -o "$O/obj/$f.o"
    fi
  done
  "$R/light.sh" g++ -o "$O/hy41_prefill_engine" "$O/obj/"*.o -lpthread -ldl
  echo "BUILT $O/hy41_prefill_engine"
}

do_dry() {
  local M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
  local T=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf
  local P=$R/ref/work/golden
  (cd "$O/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 32 --context 2048 --one-step --all-logits --decode-after 1 --case "en:$P/en.i32:0,1,16,30,31" --out "$O/dump-dry"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 32 --context 2048 --decode-after 1 --case "tool:$P/tool.i32"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 64 --allow-large-batch --context 2048 --one-step --all-logits --decode-after 1 --case "de:$P/de.i32:0,1,16,37,38" --out "$O/dump-dry"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 64 --allow-large-batch --context 2048 --decode-after 1 --case "tool:$P/tool.i32"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 128 --allow-large-batch --context 2048 --all-logits --decode-after 1 --case "tool:$P/tool.i32:0,1,16,219,220" --out "$O/dump-dry"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 128 --allow-large-batch --context 2048 --decode-after 1 --case "tool:$P/tool.i32"
  "$O/hy41_prefill_engine" --dry --model "$M" --table "$T" --mod "$O/mod" --batch 128 --allow-large-batch --context 2048 --router-bf16 --decode-after 1 --case "en:$P/en.i32:0,1,16,30,31" --case "tool:$P/tool.i32:0,1,16,219,220" --out "$O/dump-dry"
}

case ${1:-all} in
  kernels) do_kernels;;
  gates) do_gates;;
  engine) do_engine;;
  dry) do_dry;;
  all) do_kernels; do_gates; do_engine; do_dry;;
  *) echo "usage: $0 {kernels|gates|engine|dry|all}"; exit 2;;
esac
