#!/bin/bash
set -euo pipefail
BASE=/srv/dev-bulk/builds/hy41/multi-opt
ENG="$BASE/build/hy41_flash_p9"
MOD="$BASE/build/mod_p9"
GUARD="/srv/dev/opt/vegajet-hy41/hy41-multi-v1/guarded.py"
DRV="$BASE/bench_driver.py"

export VJ_VA_SLIDE=1 VJ_HY41_INDEP_ATTN=1 VJ_HY41_INDEP_FAR=1 VJ_HY41_DIRECT=4
export VJ_HY41_FAR_QUERY=1 VJ_HY41_RMP=1 HY41_TRACE_COMMITTED=2 HY41_RESET_FAR_PADDING=1
export HY41_WIDE_SPEC=1 HY41_SLOT_SPEC=1 HY41_SLOT_DFLY=1
export VJ_HY41_WIDE_RELAY=1 VJ_HY41_WIDE_DENSE=2 VJ_HY41_WIDE_ATTN=1
export HY41_WIDE_DFLY_BATCH=1 HY41_WIDE_DFLY_FUSED=1
export VJ_HY41_WIDE_FAR=1 HY41_WIDE_PEER_FILL=1 HY41_WIDE_DFLY_FULL=1
# Standalone AcceptMoE (lossless FP32 BAR0, INT8=0):
export VJ_HY41_WIDE_INT8_AR=0
export VJ_HY41_ACCEPT_MOE=1
export VJ_HY41_ACCEPT_MOE_TAIL=0.10
export VJ_HY41_ACCEPT_MOE_MIN_K=8
export HY41_MRI_ALL=0

run_arm() {
  local name=$1 width=$2 wrows=$3 ctx=$4 waves=$5
  echo "=== $name (C=$width, M=$wrows, INT8=0, AMOE=1 tail=0.10 minK=8) ==="
  mkdir -p "$BASE/$name"
  HY41_WIDE_ROWS="$wrows" HY41_WIDE_MAX_K=3 \
    python3 -IB "$GUARD" python3 -IB "$DRV" \
    --engine "$ENG" --mod "$MOD" --slot-width "$width" --context "$ctx" --cache q5 \
    --out-dir "$BASE/$name" --waves "$waves" \
    > "$BASE/$name/run.stdout.log" 2> "$BASE/$name/run.stderr.log"
  tail -n 6 "$BASE/$name/run.stdout.log"
  sleep 4
}

run_arm p9w2-c2-amoe-only 2  8 483200 "joint:2:3k:200,joint:2:edit:200"
run_arm p9w2-c3-amoe-only 3 12 298112 "joint:3:3k:200,joint:3:edit:200"
