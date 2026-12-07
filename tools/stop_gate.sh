#!/usr/bin/env bash
set -euo pipefail

REPO="/srv/dev/projects/vegajet-universal"
SPRINT_JSON="$REPO/.hermes/FINAL_SPRINT.json"
GPU_BUILD="/srv/dev-bulk/vj-universal/gpu-gate"
CPU_BUILD="/srv/dev-bulk/vj-universal/cpu-werror"

cd "$REPO"

echo "[stop_gate] 0. Checking Permanent Engine Constitution (docs/PERMANENT_DIRECTIVE.md)..."
for cf in "$REPO/AGENTS.md" "$REPO/GEMINI.md" "$REPO/docs/PERMANENT_DIRECTIVE.md"; do
  if [[ ! -f "$cf" ]] || ! grep -q "THE CORE LAW OF VEGAJET" "$cf"; then
    echo "[stop_gate] FAIL: Permanent Engine Constitution missing or incomplete in $cf!"
    exit 1
  fi
done

echo "[stop_gate] 1. Checking forbidden file edits (qwen4exp freeze)..."
if git diff --name-only 99cf071..HEAD -- ops/kernels/vj_qwen4exp.hip ops/qwen4exp_launch.hpp models/qwen4exp/ | grep -q .; then
  echo "[stop_gate] FAIL: Forbidden files modified!"
  exit 1
fi
if git status --porcelain -- ops/kernels/vj_qwen4exp.hip ops/qwen4exp_launch.hpp models/qwen4exp/ | grep -q .; then
  echo "[stop_gate] FAIL: Forbidden files have uncommitted changes!"
  exit 1
fi

echo "[stop_gate] 2. Running tools/privacy_audit.sh..."
bash "$REPO/tools/privacy_audit.sh"

echo "[stop_gate] 3. Checking HSACO gates & ISA scan..."
if [[ -x "$GPU_BUILD/vj_hsaco_gate" ]]; then
  "$GPU_BUILD/vj_hsaco_gate" "$REPO/ops/kernels/hsaco_gates.txt" "$GPU_BUILD/hsaco"
fi
if [[ -x "$GPU_BUILD/vj_isa_scan" ]]; then
  for h in "$GPU_BUILD"/hsaco/vj_universal_vm*.hsaco "$GPU_BUILD"/hsaco/vj_vm_*.hsaco; do
    [[ -f "$h" ]] && "$GPU_BUILD/vj_isa_scan" "$h"
  done
fi

echo "[stop_gate] 4. Running CPU -Werror ctest..."
if [[ -d "$CPU_BUILD" ]]; then
  ctest --test-dir "$CPU_BUILD" --output-on-failure -R "test_offline_ref_qwen4_tp3|test_universal_serve_e2e|test_vm_split_policy|test_universal_e2e"
fi

echo "[stop_gate] 5. Checking FINAL_SPRINT.json milestone & hard latency gates..."
python3 - "$SPRINT_JSON" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
ms = data.get("milestones", {})
incomplete = [k for k in ["M1", "M2", "M3", "M4", "M5"] if ms.get(k, {}).get("status") != "DONE"]
if incomplete:
    print(f"[stop_gate] PENDING milestones: {', '.join(incomplete)}")
    sys.exit(2)
gates = data.get("hard_gates", {})
m5 = ms.get("M5", {}).get("measured_toks", {})
checks = [
    ("qwen4_35b_m1_raw", gates.get("qwen4_35b_m1_raw_toks_min", 155.0)),
    ("qwen4_35b_spec", gates.get("qwen4_35b_spec_toks_min", 250.0)),
    ("qwen4_35b_pp512", gates.get("qwen4_35b_pp512_toks_min", 800.0)),
    ("flint_q8_m1_raw", gates.get("flint_q8_m1_raw_toks_min", 66.0)),
    ("flint_q8_pp512", gates.get("flint_q8_pp512_toks_min", 1000.0)),
]
failed = []
for k, mn in checks:
    val = m5.get(k, 0.0)
    if val < mn:
        failed.append(f"{k}={val:.1f} < {mn:.1f}")
if failed:
    print(f"[stop_gate] HARD LATENCY GATES NOT MET: {', '.join(failed)}")
    sys.exit(3)
print("[stop_gate] ALL MILESTONES M1..M5 & HARD LATENCY GATES PASS!")
PY
