#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-312 — gfx900 (MI25) fallback kernels, hardware-only (hw:gfx900).
#
# What is proven on CPU: the scalar oracles and the explicit ISA dispatch/refusal are C312 CPU
# work; they do not prove gfx900 code objects run. This job list is the rig half.
#
# Refusal: exits 77 (skip, NOT success) unless a KFD node with gfx_target_version 90000 (gfx900)
# and simd_count > 0 is present. Read-only sysfs probe; no power, clocks, VBIOS or module changes.
#
# Preconditions: TheRock 7.12 toolchain (VEGAJET_ROCM_PATH), VEGAJET_MODEL_PATH (a real 30B MoE
# model), a reserved MI25. Card ordinals are `tools/rig_queue.sh --cards` ordinals (DRM order).
#
# Pass criterion (all jobs):
#   * the gfx900 target set builds with no gfx906 v_dot4/v_dot8 in any code object, every object
#     passes vj_hsaco_gate and vj_isa_scan, private segment is 0 B, and the offline audit exits 0;
#   * ISA dispatch refuses gfx900-only kernels on gfx906 and vice versa (no silent fallback);
#   * qualify on the MI25 reports verdict "qualified": parity 129/129, 600 s soak, 0 UE/0 DE;
#   * a real 30B MoE serving run completes with 129/129 parity and 0 B spill, and its tok/s is
#     recorded for the release note — no support claim follows from fixture tests alone.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
ROCM=${VEGAJET_ROCM_PATH:-}
BUILD=${VJ312_BUILD:-$REPO/build/gpu-gfx900}
OUT=${VJ312_OUT:-$REPO/rig-results/vj312}
MODEL=${VEGAJET_MODEL_PATH:-}

want=90000    # gfx900 = 9.00.0, the decimal form the kernel prints in gfx_target_version
TOPO=${VJ_KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology}
nodes=()
for p in "$TOPO"/nodes/*/properties; do
    [[ -f $p ]] || continue
    v=$(awk '$1=="gfx_target_version"{print $2}' "$p")
    s=$(awk '$1=="simd_count"{print $2}' "$p")
    [[ ${v:-0} == "$want" && ${s:-0} -gt 0 ]] || continue
    nodes+=("$(basename "$(dirname "$p")")")
done
if (( ${#nodes[@]} == 0 )); then
    echo "REFUSE hw:gfx900 — no gfx900 node (gfx_target_version $want) in $TOPO" \
         "with simd_count > 0; VJ-312 needs a physical MI25." >&2
    exit 77
fi
echo "hw:gfx900 present — KFD node(s): ${nodes[*]}"
if (( ${#nodes[@]} > 1 )); then
    : "${VJ312_CARDS:?several gfx900 nodes; set VJ312_CARDS to the rig_queue ordinals, e.g. 2}"
    CARDS=$VJ312_CARDS
else
    CARDS=${VJ312_CARDS:-0}
fi
[[ -n $MODEL ]] || { echo "VJ-312: set VEGAJET_MODEL_PATH (a 30B MoE model)" >&2; exit 1; }
[[ -n $ROCM ]] || { echo "VJ-312: set VEGAJET_ROCM_PATH (TheRock 7.12)" >&2; exit 1; }

mkdir -p "$OUT"
cd "$REPO"

# Build the gfx900 target set. CPU work, no card lock; -j2 keeps the rig usable for other agents.
# No gfx900 preset exists on purpose: the arch is a cache variable, not a supported default.
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=OFF \
      -DVEGAJET_GFX_ARCH=gfx900 -DVEGAJET_ROCM_PATH="$ROCM" >"$OUT/configure-gfx900.log" 2>&1
cmake --build "$BUILD" -j2 >"$OUT/build-gfx900.log" 2>&1
[[ -x $BUILD/vegajet ]] || { echo "VJ-312: no vegajet at $BUILD after the build" >&2; exit 1; }
: "${VJ312_HSACO_DIR:=$BUILD/hsaco}"

# Job 1: code-object gate + ISA scan + offline audit of the gfx900 fallback set.
# Pass: every object gate/scan clean, no v_dot4/v_dot8 (absent on gfx900), 0 B private segment.
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 900 --label VJ-312-obj-audit -- \
    sh -c "'$BUILD/vj_hsaco_gate' '$VJ312_HSACO_DIR'/*.hsaco && \
           '$BUILD/vj_isa_scan' '$VJ312_HSACO_DIR'/*.hsaco && \
           python3 tools/hsaco_audit.py --json '$OUT/hsaco-audit.json'" \
    | tee "$OUT/VJ-312-obj-audit.txt"

# Job 2: explicit ISA dispatch/refusal, proven on the CPU binary next to the GPU jobs.
# Pass: gfx900-only kernel on a gfx906 card refuses with a typed error, and the reverse, with no
# silent fallback and no partial buffer write. The dispatch probe must be named explicitly because
# its test id is not registered yet; it exits 77 when absent, so the gap stays visible.
: "${VJ312_DISPATCH_PROBE:=}"
if [[ -n $VJ312_DISPATCH_PROBE && -x $VJ312_DISPATCH_PROBE ]]; then
    tools/rig_queue.sh --cards "$CARDS" --priority 2 --timeout 300 --label VJ-312-dispatch-refusal -- \
        "$VJ312_DISPATCH_PROBE" | tee "$OUT/VJ-312-dispatch.txt"
else
    echo "SKIP VJ-312 dispatch/refusal: the probe is C312 CPU work (not in this tree yet);" \
         "set VJ312_DISPATCH_PROBE once it exists" | tee "$OUT/VJ-312-dispatch.txt"
fi

# Job 3: community qualification on the MI25 (parity 129/129, 600 s soak, RAS/ECC delta).
# Pass: verdict "qualified" with all three gpu_steps "pass".
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 5400 --label VJ-312-qualify -- \
    "$BUILD/vegajet" qualify --model "$MODEL" --hsaco-dir "$VJ312_HSACO_DIR" --out "$OUT/qualify.json" \
    | tee "$OUT/VJ-312-qualify.txt"
python3 - "$OUT/qualify.json" <<'PY'
import json, sys
q = json.load(open(sys.argv[1]))
assert q["verdict"] == "qualified", q["verdict"] + ": " + ", ".join(
    s["name"] + "=" + s["status"] for s in q["gpu_steps"])
assert [s["status"] for s in q["gpu_steps"]] == ["pass", "pass", "pass"], q["gpu_steps"]
print("qualified", q["sku"], "parity=pass soak=pass ecc=pass")
PY

# Job 4: actual 30B MoE serving on the MI25, through the engine (not a fixture).
# Pass: 129/129 parity in the run log, 0 B spill, a non-empty generation, and the tok/s line kept
# verbatim for the release notes. Without the engine switch (C312-6) this job has no runner: fail
# closed rather than invent one.
: "${VJ312_MOE_JOB:?executable 30B MoE serving runner required (C312-6 engine switch)}"
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 5400 --label VJ-312-moe-serve -- \
    "$VJ312_MOE_JOB" --model "$MODEL" --out "$OUT/moe-serve.json" \
    | tee "$OUT/VJ-312-moe-serve.txt"
grep -q "129/129" "$OUT/VJ-312-moe-serve.txt" || { echo "VJ-312: MoE serving parity failed" >&2; exit 1; }
python3 - "$OUT/moe-serve.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert int(d.get("spill_bytes", -1)) == 0, d.get("spill_bytes")
assert d.get("parity") == "129/129", d.get("parity")
assert int(d.get("completion_tokens", 0)) > 0, "no tokens generated"
print("30B MoE served on gfx900: %.2f tok/s, parity 129/129, 0 B spill" % float(d["decode_tok_s"]))
PY
