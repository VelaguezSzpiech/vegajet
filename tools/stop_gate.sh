#!/usr/bin/env bash
set -euo pipefail

REPO="/srv/dev/projects/vegajet-universal"
SPRINT_JSON="$REPO/.hermes/FINAL_SPRINT.json"
GPU_BUILD="/srv/dev-bulk/vj-universal/gpu-gate"
CPU_BUILD="/srv/dev-bulk/vj-universal/cpu-werror"

cd "$REPO"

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

echo "[stop_gate] 5. Checking FINAL_SPRINT.json milestone completion..."
python3 - "$SPRINT_JSON" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
ms = data.get("milestones", {})
incomplete = [k for k in ["M1", "M2", "M3", "M4", "M5"] if ms.get(k, {}).get("status") != "DONE"]
if incomplete:
    print(f"[stop_gate] PENDING milestones: {', '.join(incomplete)}")
    sys.exit(2)
print("[stop_gate] ALL MILESTONES M1..M5 DONE!")
PY
