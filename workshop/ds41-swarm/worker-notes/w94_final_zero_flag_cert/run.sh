#!/usr/bin/env bash
set -euo pipefail
OUT=/srv/dev-bulk/vj-ds41-swarm/w94_final_zero_flag_cert
SOCK="$OUT/bench.sock"
rm -f "$SOCK"
free -h

/usr/local/bin/gpuq run --cards 0,1,2 --wait 60 --max-sec 540 --purpose w94_zero_flag_cert -- bash -lc '
  set -euo pipefail
  /usr/local/bin/gpuq verify
  OUT=/srv/dev-bulk/vj-ds41-swarm/w94_final_zero_flag_cert
  SOCK="$OUT/bench.sock"
  rm -f "$SOCK"
  # ZERO MTP tuning flags — 100% driven by core/ds41_defaults.hpp!
  export VJ_ALLOW_GPU=1
  export VEGAJET_VRAM_ARENA_GIB=30.2
  export VJ_DS41_DSPARK=1
  export VEGAJET_PREFIX_CACHE=0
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
