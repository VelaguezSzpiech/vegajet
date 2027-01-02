#!/bin/bash
set -euo pipefail
BASE=/srv/dev-bulk/builds/hy41/multi-opt
ENG="$BASE/build/hy41_flash_p7w2"
MOD="$BASE/build/mod_p7"
GUARD="/srv/dev/opt/vegajet-hy41/hy41-multi-v1/guarded.py"
DRV="$BASE/bench_driver.py"

export VJ_VA_SLIDE=1 VJ_HY41_INDEP_ATTN=1 VJ_HY41_INDEP_FAR=1 VJ_HY41_DIRECT=4
export VJ_HY41_FAR_QUERY=1 VJ_HY41_RMP=1 HY41_TRACE_COMMITTED=2 HY41_RESET_FAR_PADDING=1
export HY41_WIDE_SPEC=1 HY41_SLOT_SPEC=1 HY41_SLOT_DFLY=1
export VJ_HY41_WIDE_RELAY=1 VJ_HY41_WIDE_DENSE=0 HY41_WIDE_DFLY_BATCH=1
export HY41_MRI_ALL=1

echo "=== 1/2: p7a-c2 (C=2, M=8, PlanCache + RelayM12 + BatchDFly2.1) ==="
mkdir -p "$BASE/p7a-c2"
HY41_WIDE_ROWS=8 python3 -IB "$GUARD" python3 -IB "$DRV" \
  --engine "$ENG" --mod "$MOD" --slot-width 2 --context 481280 --cache q5 \
  --out-dir "$BASE/p7a-c2" --waves "joint:2:3k:200,joint:2:edit:200" \
  > "$BASE/p7a-c2/run.stdout.log" 2> "$BASE/p7a-c2/run.stderr.log"
tail -n 8 "$BASE/p7a-c2/run.stdout.log"

sleep 4

echo "=== 2/2: p7a-c3 (C=3, M=12, PlanCache + RelayM12 + BatchDFly2.1) ==="
mkdir -p "$BASE/p7a-c3"
HY41_WIDE_ROWS=12 python3 -IB "$GUARD" python3 -IB "$DRV" \
  --engine "$ENG" --mod "$MOD" --slot-width 3 --context 294912 --cache q5 \
  --out-dir "$BASE/p7a-c3" --waves "joint:3:3k:200,joint:3:edit:200" \
  > "$BASE/p7a-c3/run.stdout.log" 2> "$BASE/p7a-c3/run.stderr.log"
tail -n 10 "$BASE/p7a-c3/run.stdout.log"
