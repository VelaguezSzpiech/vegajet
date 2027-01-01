#!/usr/bin/env bash
set -euo pipefail
OUT=/srv/dev-bulk/vj-ds41-swarm/w91_live_ultra_stack
SOCK="$OUT/bench.sock"
rm -f "$SOCK"

# Explicitly SIGSTOP all alive offline agents during cold 40L load
STOP_PIDS=()
for d in w88_opus_tree_verify_wire w88_opus_m12_fused_unblock w88_ds_k0_fast_raw_spine w88_ds_pmc_gu_roofline w90_astra_9_verify_m2_m3_ultra_lean w90_astra_11_m1_k0_raw_spine_fast w91_astra_12_m12_400toks_crush w91_astra_13_combine_rq_and_moe_prep_m12 w91_astra_14_prose_accept_091_audit; do
  pf="/srv/dev-bulk/vj-ds41-swarm/$d/wrapper.pid"
  if [ -f "$pf" ]; then
    p=$(cat "$pf" 2>/dev/null || true)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      STOP_PIDS+=("$p")
      for cp in $(pgrep -P "$p" 2>/dev/null || true); do
        STOP_PIDS+=("$cp")
      done
    fi
  fi
done

resume_workers() {
  for p in "${STOP_PIDS[@]:-}"; do
    [ -n "$p" ] && kill -CONT "$p" 2>/dev/null || true
  done
}
trap resume_workers EXIT

echo "[host] pausing ${#STOP_PIDS[@]} offline worker PIDs"
for p in "${STOP_PIDS[@]:-}"; do
  kill -STOP "$p" 2>/dev/null || true
done
sleep 1
free -h

/usr/local/bin/gpuq run --cards 0,1,2 --wait 60 --max-sec 540 --purpose w91_ultra_stack_mri -- bash -lc '
  set -euo pipefail
  /usr/local/bin/gpuq verify
  OUT=/srv/dev-bulk/vj-ds41-swarm/w91_live_ultra_stack
  SOCK="$OUT/bench.sock"
  rm -f "$SOCK"
  export VJ_ALLOW_GPU=1
  export VEGAJET_VRAM_ARENA_GIB=30.2
  export VJ_HOTSWAP_ALLOW_DYNAMIC_M=1
  export VJ_DS41_DSPARK=1
  export VJ_DS41_DSPARK_V4=0
  export VJ_DS41_DSPARK_SMART_EXIT=1
  export VJ_DS41_DSPARK_DYN_SHORTLIST=0
  export VEGAJET_PREFIX_CACHE=0
  export VEGAJET_DS41_VERIFY=12
  export VJ_DS41_VERIFY_M2_ULTRA=1
  export VJ_DS41_VERIFY_DENSE_PAIR=1
  export VJ_DS41_VERIFY_HOST_ZERO=1
  export VJ_DS41_VERIFY_MOE_PREP_FUSE=1
  export VJ_DS41_VERIFY_COMBINE_RQ_FUSE=0
  export VJ_DS41_VERIFY_MEGA_FUSE=1
  export VJ_DS41_SPEC_SPLICE=1
  export VJ_DS41_VERIFY_AR_V6=1
  export VJ_DS41_VERIFY_FLAT_FUSE=0
  export VJ_DS41_DEPTH_GOV=0
  export VJ_DS41_VERIFY_LEAN_M2=1
  export VJ_DS41_VERIFY_MRI=1
  export VJ_DSPARK_MRI=1
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet bench \
    $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d \
    --tp 3 --ctx 4096 --arena-gib 30.2 \
    --serve-socket "$SOCK" --idle-timeout 300 \
    > "$OUT/server.out" 2> "$OUT/server.err" &
  SPID=$!
  trap "kill -INT $SPID 2>/dev/null || true; sleep 3; kill -9 $SPID 2>/dev/null || true" EXIT
  python3 /srv/dev-bulk/vj-ds41-swarm/w90_full_mri_client.py "$SOCK" | tee "$OUT/client.log"
  wait "$SPID" || true
'
