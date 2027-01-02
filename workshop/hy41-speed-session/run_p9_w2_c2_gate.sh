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

# 1. Wave 1 Locked Lossless C=2 (after reverting rows_lane8_m12 & rmc_win_wide)
run_arm p9w1-lock-c2       0 0 0 2 8 483200 3 "joint:2:3k:200,joint:2:edit:200"
# 2. Wave 2 Standalone INT8 BAR0 C=2 (MRI=1)
run_arm p9w2-c2-int8only   1 1 0 2 8 483200 3 "joint:2:3k:200,joint:2:edit:200"
# 3. Wave 2 Full Turbo (INT8 BAR0 + AcceptMoE) C=2 (MRI=1)
run_arm p9w2-c2-turbo-mri  1 1 1 2 8 483200 3 "joint:2:3k:200,joint:2:edit:200"
# 4. Wave 2 Full Turbo C=2 matched uninstrumented control (MRI=0)
run_arm p9w2-c2-turbo-fast 0 1 1 2 8 483200 3 "joint:2:3k:200,joint:2:edit:200"
