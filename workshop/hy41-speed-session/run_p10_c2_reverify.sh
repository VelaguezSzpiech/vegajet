#!/bin/bash
set -euo pipefail
BASE=/srv/dev-bulk/builds/hy41/multi-opt
ENG="$BASE/build/hy41_flash_p10"
MOD="$BASE/build/mod_p10"
GUARD="/srv/dev/opt/vegajet-hy41/hy41-multi-v1/guarded.py"
DRV="$BASE/bench_driver.py"

export VJ_VA_SLIDE=1 VJ_HY41_INDEP_ATTN=1 VJ_HY41_INDEP_FAR=1 VJ_HY41_DIRECT=4
export VJ_HY41_FAR_QUERY=1 VJ_HY41_RMP=1 HY41_TRACE_COMMITTED=2 HY41_RESET_FAR_PADDING=1
export HY41_WIDE_SPEC=1 HY41_SLOT_SPEC=1 HY41_SLOT_DFLY=1
export VJ_HY41_WIDE_RELAY=1 VJ_HY41_WIDE_DENSE=2 VJ_HY41_WIDE_ATTN=1
export VJ_HY41_WIDE_FAR=1 HY41_WIDE_PEER_FILL=1
export HY41_WIDE_DFLY_BATCH=1 HY41_WIDE_DFLY_FUSED=1 HY41_WIDE_DFLY_FULL=1
export HY41_WIDE_DFLY_BAR0_BATCH=1
export VJ_HY41_WIDE_INT8_AR=0 VJ_HY41_ACCEPT_MOE=0
export HY41_MRI_ALL=0

run_arm() {
  local name=$1 width=$2 wrows=$3 ctx=$4 waves=$5
  echo "=== $name (Phase 10 Clean C=2, M=$wrows, MRI=0) ==="
  mkdir -p "$BASE/$name"
  HY41_WIDE_ROWS="$wrows" HY41_WIDE_MAX_K=3 \
    python3 -IB "$GUARD" python3 -IB "$DRV" \
    --engine "$ENG" --mod "$MOD" --slot-width "$width" --context "$ctx" --cache q5 \
    --out-dir "$BASE/$name" --waves "$waves" \
    > "$BASE/$name/run.stdout.log" 2> "$BASE/$name/run.stderr.log"
  tail -n 6 "$BASE/$name/run.stdout.log"
  sleep 4
}

run_arm p10-c2-3k-clean 2 8 483200 "joint:2:3k:200,joint:2:edit:200"
run_arm p10-c2-64k-clean 2 8 483200 "joint:2:64k:200:0+1"
