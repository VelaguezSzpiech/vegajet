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

run_arm() {
  local name=$1 mri=$2 int8=$3 amoe=$4 width=$5 wrows=$6 ctx=$7 maxk=$8 waves=$9
  echo "=== $name (C=$width, M=$wrows, maxK=$maxk, MRI=$mri, INT8=$int8, AMOE=$amoe) ==="
  mkdir -p "$BASE/$name"
  HY41_MRI_ALL="$mri" VJ_HY41_WIDE_INT8_AR="$int8" VJ_HY41_ACCEPT_MOE="$amoe" \
    HY41_WIDE_ROWS="$wrows" HY41_WIDE_MAX_K="$maxk" \
    python3 -IB "$GUARD" python3 -IB "$DRV" \
    --engine "$ENG" --mod "$MOD" --slot-width "$width" --context "$ctx" --cache q5 \
    --out-dir "$BASE/$name" --waves "$waves" \
    > "$BASE/$name/run.stdout.log" 2> "$BASE/$name/run.stderr.log"
  tail -n 6 "$BASE/$name/run.stdout.log"
  sleep 4
}

# 1. Wave 1 Locked Lossless C=3
run_arm p9w1-lock-c3       0 0 0 3 12 298112 3 "joint:3:3k:200,joint:3:edit:200"
# 2. Wave 2 Full Turbo C=3 (MRI=1)
run_arm p9w2-c3-turbo-mri  1 1 1 3 12 298112 3 "joint:3:3k:200,joint:3:edit:200"
# 3. Wave 2 Full Turbo C=3 matched uninstrumented control (MRI=0)
run_arm p9w2-c3-turbo-fast 0 1 1 3 12 298112 3 "joint:3:3k:200,joint:3:edit:200"
# 4. Optional Wave 2 Full Turbo C=4 (M=12, K=2, 188K Q5 — promote ONLY if > 59.69 plain)
run_arm p9w2-c4-turbo-fast 0 1 1 4 12 188416 2 "joint:4:3k:200,joint:4:edit:200:0+1+2+0"
