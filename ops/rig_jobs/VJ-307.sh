#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-307 — MI100 (gfx908) qualification and MFMA prefill, hardware-only (hw:mi100).
#
# What is proven on CPU: nothing in this file. gfx908 correctness, the MFMA prefill kernels and the
# scalar/tail oracles are VJ-212/VJ-307 code work; the CPU half of the family dispatch is
# `test_gpu_family`. This job list is the rig half and claims no card by itself.
#
# Refusal: exits 77 (skip, NOT success) unless a KFD node with gfx_target_version 90008 (gfx908)
# and simd_count > 0 is present. Read-only sysfs probe; no power, clocks, VBIOS or module changes.
#
# Preconditions: TheRock 7.12 toolchain (VEGAJET_ROCM_PATH), VEGAJET_MODEL_PATH, the MI50 prefill
# baseline from the previous gfx906 run, and a free MI100. Card ordinals are
# `tools/rig_queue.sh --cards` ordinals (DRM order), not KFD node ids.
#
# Pass criterion (all four jobs):
#   * every gfx908 code object passes vj_hsaco_gate and vj_isa_scan, the offline audit exits 0,
#     the ISA is gfx908 and private segment is 0 B on every kernel;
#   * qualify on the MI100 reports verdict "qualified": parity 129/129, 600 s soak, 0 UE/0 DE;
#   * the MFMA prefill runner beats the MI50 baseline by >= 2.0x at equal parity (measured, not
#     inferred from matrix-core peak rates), and 0 B spill;
#   * the rig_queue JSON line of every job has rc=0 and no ECC delta appears between jobs.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
ROCM=${VEGAJET_ROCM_PATH:-}
BIN=${VJ307_BIN:-$REPO/build/gpu-gfx908/vegajet}
OUT=${VJ307_OUT:-$REPO/rig-results/vj307}
MODEL=${VEGAJET_MODEL_PATH:-}

want=90008    # gfx908 = 9.00.8, the decimal form the kernel prints in gfx_target_version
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
    echo "REFUSE hw:mi100 — no gfx908 node (gfx_target_version $want) in $TOPO" \
         "with simd_count > 0; VJ-307 needs a physical MI100." >&2
    exit 77
fi
echo "hw:mi100 present — KFD node(s): ${nodes[*]}"
if (( ${#nodes[@]} > 1 )); then
    : "${VJ307_CARDS:?several MI100 nodes; set VJ307_CARDS to the rig_queue ordinals, e.g. 1}"
    CARDS=$VJ307_CARDS
else
    CARDS=${VJ307_CARDS:-0}
fi
[[ -n $MODEL ]] || { echo "VJ-307: set VEGAJET_MODEL_PATH" >&2; exit 1; }
[[ -n $ROCM ]] || { echo "VJ-307: set VEGAJET_ROCM_PATH (TheRock 7.12)" >&2; exit 1; }

mkdir -p "$OUT"
cd "$REPO"

# Build the gfx908 target set. CPU work, no card lock; -j2 keeps the rig usable for other agents.
cmake -S . -B build/gpu-gfx908 -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=OFF \
      -DVEGAJET_GFX_ARCH=gfx908 -DVEGAJET_ROCM_PATH="$ROCM" >"$OUT/configure-gfx908.log" 2>&1
cmake --build build/gpu-gfx908 -j2 >"$OUT/build-gfx908.log" 2>&1
[[ -x $BIN ]] || { echo "VJ-307: no vegajet at $BIN after the build" >&2; exit 1; }
BDIR=$(dirname "$BIN")
: "${VJ307_HSACO_DIR:=$REPO/build/gpu-gfx908/hsaco}"

# Job 1: code-object gate + ISA scan + offline metadata audit of the gfx908 set.
# Pass: exit 0 for every .hsaco, ISA gfx908, private segment 0 B, audit writes the JSON report.
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 900 --label VJ-307-obj-audit -- \
    sh -c "'$BDIR/vj_hsaco_gate' '$VJ307_HSACO_DIR'/*.hsaco && \
           '$BDIR/vj_isa_scan' '$VJ307_HSACO_DIR'/*.hsaco && \
           python3 tools/hsaco_audit.py --arch gfx908 --json '$OUT/hsaco-audit.json'" \
    | tee "$OUT/VJ-307-obj-audit.txt"

# Job 2: community qualification on the MI100 (parity 129/129, 600 s soak, RAS/ECC delta).
# Pass: verdict "qualified" with all three gpu_steps "pass".
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 5400 --label VJ-307-qualify -- \
    "$BIN" qualify --model "$MODEL" --hsaco-dir "$VJ307_HSACO_DIR" --out "$OUT/qualify.json" \
    | tee "$OUT/VJ-307-qualify.txt"
python3 - "$OUT/qualify.json" <<'PY'
import json, sys
q = json.load(open(sys.argv[1]))
assert q["verdict"] == "qualified", q["verdict"] + ": " + ", ".join(
    s["name"] + "=" + s["status"] for s in q["gpu_steps"])
assert [s["status"] for s in q["gpu_steps"]] == ["pass", "pass", "pass"], q["gpu_steps"]
print("qualified", q["sku"], "parity=pass soak=pass ecc=pass")
PY

# Job 3: MFMA prefill A/B against the MI50 baseline. The runner binary is not in this tree yet
# (kernels beside ops/kernels/vj_prefill_gemm.hip are C307 work), so the job fails closed instead
# of guessing a CLI. Contract: `$VJ307_PREFILL_JOB --model MODEL --json-out PATH` writes
# {"parity":"129/129","spill_bytes":0,"prefill_tok_s":<number>} and exits 0 only on a clean run.
: "${VJ307_PREFILL_JOB:?executable MFMA prefill runner required (parity 129/129, spill_bytes, prefill_tok_s)}"
: "${VJ307_MI50_BASELINE:?approved MI50 prefill baseline JSON from the gfx906 run required}"

# Job 4a: MI50 (gfx906) leg on the same rig, same model and runner.
# Pass: parity 129/129, 0 B spill, prefill_tok_s recorded as the denominator.
tools/rig_queue.sh --cards "${VJ307_MI50_CARD:-0}" --priority 2 --timeout 3600 --label VJ-307-mi50 -- \
    "$VJ307_PREFILL_JOB" --model "$MODEL" --json-out "$OUT/prefill-mi50.json" \
    | tee "$OUT/VJ-307-mi50.txt"

# Job 4b: MI100 (gfx908) leg.
# Pass: parity 129/129, 0 B spill, prefill_tok_s >= 2.0 * max(MI50 leg, baseline artifact).
tools/rig_queue.sh --cards "$CARDS" --priority 1 --timeout 3600 --label VJ-307-mi100 -- \
    "$VJ307_PREFILL_JOB" --model "$MODEL" --json-out "$OUT/prefill-mi100.json" \
    | tee "$OUT/VJ-307-mi100.txt"

python3 - "$OUT" "$VJ307_MI50_BASELINE" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
base = json.loads(pathlib.Path(sys.argv[2]).read_text())
mi50 = json.loads((out / "prefill-mi50.json").read_text())
mi100 = json.loads((out / "prefill-mi100.json").read_text())
for tag, d in (("mi50", mi50), ("mi100", mi100)):
    assert d.get("parity") == "129/129", (tag, d.get("parity"))
    assert int(d.get("spill_bytes", -1)) == 0, (tag, d.get("spill_bytes"))
denom = max(float(mi50["prefill_tok_s"]), float(base["prefill_tok_s"]))
ratio = float(mi100["prefill_tok_s"]) / denom
print("prefill mi50=%.2f mi100=%.2f tok/s ratio=%.2fx (bar 2.0x)" %
      (float(mi50["prefill_tok_s"]), float(mi100["prefill_tok_s"]), ratio))
assert ratio >= 2.0, "MI100 MFMA prefill below the 2x bar: %.2fx" % ratio
PY
