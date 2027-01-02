#!/usr/bin/env bash
# Offline release prerequisite. Never accept HSACOs from an existing build.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GATE_BIN_DIR:?set to directory containing vj_hsaco_gate and vj_isa_scan}"
export ROCM_PATH="${ROCM_PATH:-/srv/dev/opt/therock-7.12}"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
for name in fitq_ep3 fitq_shared fitq_verify_shared; do
    src=ops/kernels/vj_ds41_$name
    obj=$out/$name
    "$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I . -o "$obj.bundle" "$src.hip"
    "$ROCM_PATH/llvm/bin/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
        --input="$obj.bundle" --output="$obj.hsaco" --unbundle
    "$GATE_BIN_DIR/vj_hsaco_gate" "$obj.hsaco"
    "$GATE_BIN_DIR/vj_isa_scan" "$obj.hsaco"
    limits=(--max-vgpr 40 --max-lds 10922)
    if [[ $name == fitq_shared ]]; then limits=(--max-vgpr 48 --max-lds 16384); fi
    extra=(--src ops/kernels/vj_ds41_k7_moe.hip)
    if [[ $name == fitq_ep3 ]]; then extra=(--no-atomics); fi
    # --audit selects a separate mode; run the ABI/resource checks first.
    python3 tools/vj_strict_gate.py --gate-bin-dir "$GATE_BIN_DIR" \
        --kernarg-map "$src.kernargs" --src "$src.hip" "${extra[@]}" "${limits[@]}" "$obj.hsaco"
    # As in CMake, throughput heuristics are advisory for scalar K7 only.
    if [[ $name != fitq_shared ]]; then extra+=(--require-audit-pass); fi
    python3 tools/vj_strict_gate.py --gate-bin-dir "$GATE_BIN_DIR" --audit \
        --kernarg-map "$src.kernargs" --src "$src.hip" "${extra[@]}" "${limits[@]}" "$obj.hsaco"
    sha256sum "$obj.hsaco"
done
