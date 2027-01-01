#!/bin/bash
set -euo pipefail
BASE=/srv/dev-bulk/builds/hy41/multi-opt
ENG="$BASE/build/hy41_flash_p8"
MOD="$BASE/build/mod_p8"
GUARD="/srv/dev/opt/vegajet-hy41/hy41-multi-v1/guarded.py"
DRV="$BASE/bench_driver.py"

export VJ_VA_SLIDE=1 VJ_HY41_INDEP_ATTN=1 VJ_HY41_INDEP_FAR=1 VJ_HY41_DIRECT=4
export VJ_HY41_FAR_QUERY=1 VJ_HY41_RMP=1 HY41_TRACE_COMMITTED=2 HY41_RESET_FAR_PADDING=1
export HY41_WIDE_SPEC=1 HY41_SLOT_SPEC=1 HY41_SLOT_DFLY=1
export VJ_HY41_WIDE_RELAY=1 VJ_HY41_WIDE_DENSE=2 VJ_HY41_WIDE_ATTN=1
export HY41_WIDE_DFLY_BATCH=1 HY41_WIDE_DFLY_FUSED=1

run_arm() {
  local name=$1 mri=$2 width=$3 wrows=$4 ctx=$5 maxk=$6 waves=$7
  echo "=== $name (C=$width, M=$wrows, maxK=$maxk, MRI=$mri) ==="
  mkdir -p "$BASE/$name"
  HY41_MRI_ALL="$mri" HY41_WIDE_ROWS="$wrows" HY41_WIDE_MAX_K="$maxk" \
    python3 -IB "$GUARD" python3 -IB "$DRV" \
    --engine "$ENG" --mod "$MOD" --slot-width "$width" --context "$ctx" --cache q5 \
    --out-dir "$BASE/$name" --waves "$waves" \
    > "$BASE/$name/run.stdout.log" 2> "$BASE/$name/run.stderr.log"
  tail -n 6 "$BASE/$name/run.stdout.log"
  sleep 4
}

run_arm p8-c2-mri  1 2  8 483200 3 "joint:2:3k:200,joint:2:edit:200"
run_arm p8-c2-fast 0 2  8 483200 3 "joint:2:3k:200,joint:2:edit:200"
run_arm p8-c3-mri  1 3 12 298112 3 "joint:3:3k:200,joint:3:edit:200"
run_arm p8-c3-fast 0 3 12 298112 3 "joint:3:3k:200,joint:3:edit:200"
run_arm p8-c3-k2   0 3 12 298112 2 "joint:3:3k:200,joint:3:edit:200"
run_arm p8-c4-fast 0 4 12 188416 2 "joint:4:3k:200,joint:4:edit:200:0+1+2+0"
