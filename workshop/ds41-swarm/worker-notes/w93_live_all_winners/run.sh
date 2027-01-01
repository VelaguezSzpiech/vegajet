#!/usr/bin/env bash
set -euo pipefail
OUT=/srv/dev-bulk/vj-ds41-swarm/w93_live_all_winners
SOCK="$OUT/bench.sock"
rm -f "$SOCK"
free -h

/usr/local/bin/gpuq run --cards 0,1,2 --wait 60 --max-sec 540 --purpose w93_all_winners_clean -- bash -lc '
  set -euo pipefail
  /usr/local/bin/gpuq verify
  OUT=/srv/dev-bulk/vj-ds41-swarm/w93_live_all_winners
  SOCK="$OUT/bench.sock"
  rm -f "$SOCK"
  export VJ_ALLOW_GPU=1
  export VEGAJET_VRAM_ARENA_GIB=30.2
  export VJ_HOTSWAP_ALLOW_DYNAMIC_M=1
  export VEGAJET_HSACO_DIR=/srv/dev-bulk/vj-ds41-swarm/overlay_all_winners
  export VJ_DS41_DSPARK=1
  export VJ_DS41_DSPARK_V4=0
  export VJ_DS41_DSPARK_SMART_EXIT=1
  export VJ_DS41_DSPARK_DYN_SHORTLIST=0
  export VEGAJET_PREFIX_CACHE=0
  export VEGAJET_DS41_VERIFY=12
  export VJ_DS41_DEPTH_GOV=0
  export VJ_DS41_VERIFY_M1_K0=0
  export VJ_DS41_VERIFY_TREE=0
  export VJ_DS41_VERIFY_M2_ULTRA=1
  export VJ_DS41_VERIFY_DENSE_PAIR=0
  export VJ_DS41_VERIFY_HOST_ZERO=1
  export VJ_DS41_VERIFY_MOE_PREP_FUSE=1
  export VJ_DS41_VERIFY_COMBINE_RQ_FUSE=0
  export VJ_DS41_VERIFY_MEGA_FUSE=1
  export VJ_DS41_SPEC_SPLICE=1
  export VJ_DS41_VERIFY_AR_V6=1
  export VJ_DS41_VERIFY_FLAT_FUSE=0
  export VJ_DS41_VERIFY_LEAN_M2=1
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet bench \
    $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d \
    --tp 3 --ctx 4096 --arena-gib 30.2 \
    --serve-socket "$SOCK" --idle-timeout 300 \
    > "$OUT/server.out" 2> "$OUT/server.err" &
  SPID=$!
  trap "kill -INT $SPID 2>/dev/null || true; sleep 3; kill -9 $SPID 2>/dev/null || true" EXIT
  python3 /srv/dev-bulk/vj-ds41-swarm/w89_mega_v4_client.py "$SOCK" | tee "$OUT/client.log"
  wait "$SPID" || true
'
