#!/usr/bin/env bash
# OUTDATED (marked 2026-12-22). Do not run or source this file as it is.
# It names the pack v4.1-flash-1214-recipe-d, which was deleted on 2026-12-20 to make room for Engram on the NVMe.
# In use now: $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq
# Engram now: $MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
# Do not just swap the pack path: the flags below were tuned for recipe-d and may not suit giga-fitq.
# READY_POST_REBOOT.sh — Resumable, Fault-Tolerant Post-Reboot Promotion Ladder for DeepSeek-V4.1-Flash-1214
# (40L Recipe D + Real 203 GB Engram + 3-Stage DSpark + Zero-Tax Suffix Cascade)
#
# Usage:
#   bash /srv/dev-bulk/vj-ds41-swarm/READY_POST_REBOOT.sh [all|preflight|1|2|3|4] [--resume <results_dir>]
#
# Guardrails:
#   - Uses HOME=$HOME VJ_ALLOW_GPU=1 gpuq run --cards 0,1,2 --max-sec 300
#   - Enforces sleep 4 between exclusive runs
#   - Auto-skips any failing or regressing toggle; prints 32-64 decoded text tokens + coherence check per arm
#   - Auto-exports /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh with winning Raw and DSpark toggle sets
#   - Runs fixed VJ_DS41_FAST_PREFILL=1 LAST (Stage 4) only after Raw & DSpark winners are locked

set -euo pipefail

STAGE="all"
RESUME_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    all|preflight|1|2|3|4) STAGE="$1"; shift ;;
    --resume) RESUME_DIR="${2:-}"; shift 2 ;;
    *) echo "Usage: $0 [all|preflight|1|2|3|4] [--resume <dir>]"; exit 2 ;;
  esac
done

REPO="/srv/dev-bulk/vj-ds41-swarm/repo"
BIN="$REPO/build-gpu/vegajet"
PACK="$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d"
ENGRAM="$MNT/h/models-engram/deepseek-v4.1-flash-1214"
FRSPEC="/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin"
BEST_ENV_FILE="/srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh"

if [[ -n "$RESUME_DIR" ]]; then
  OUT="$RESUME_DIR"
  mkdir -p "$OUT"
else
  TS="$(date +%Y%m%d-%H%M%S)"
  OUT="/srv/dev-bulk/vj-ds41-swarm/post_reboot_results_${TS}"
  mkdir -p "$OUT"
fi

SCOREBOARD="$OUT/scoreboard.tsv"
STATE_FILE="$OUT/state.env"
[[ -f "$SCOREBOARD" ]] || printf "Stage\tArm\tPrompt\tTokPerSec\tMsPerTok\tParity\tCoherent\tStatus\tPromoted\tLog\n" > "$SCOREBOARD"
touch "$STATE_FILE"

PROSE_PROMPT="Explain in three short bullet points why tensor parallelism requires an AllReduce."
CODE_PROMPT="Write a clean C++20 function that performs binary search on a sorted std::vector<int> and returns std::optional<size_t>, then show two short unit test assertions."

ENGRAM_HASH="/srv/dev-bulk/vj-ds41-swarm/repo/tests/data/engram_hash_tables.bin"

BASE_ENV=(
  HOME=$HOME
  VJ_ALLOW_GPU=1
  VEGAJET_VRAM_ARENA_GIB=30.5
  VJ_ENGRAM_HASH_TABLES="$ENGRAM_HASH"
  VJ_DS41_ENGRAM_DIR="$ENGRAM"
  VJ_DS41_ENGRAM_T0=1
  VJ_DS41_WOA_FP8=1
  VJ_DS41_WOA_TP3=1
  VJ_DS41_WOA_37V=0
  VJ_DS41_K7_MOE=1
  VJ_DS41_ROUTER_DPP=1
  VJ_DS41_TRUNK_GEMV=1
  VJ_DS41_HC_FUSED=1
  VJ_DS41_ROUTER_GEMV=1
  VJ_DS41_RMS_QUANT=1
  VJ_DS41_CSA_SPLITKV=1
  VJ_DS41_RMS_PAIR=1
  VJ_DS41_K7_HC_POST=1
  VJ_DS41_RING_FUSE=1
  VJ_DS41_ROPE_FUSE=1
  VJ_DS41_FUSE_QKV=1
  VJ_DS41_FUSE_ROPE_RING=1
  VJ_DS41_FAST_HEAD=1
  VJ_AQL_PREBAKED=1
  VJ_FAST_LOAD_THREADS=4
)

BASE_TOKENS=""
BASE_TPS="0.0"
WIN_RAW_LOSSLESS=""
WIN_RAW_OPTIN=""
BEST_DSPARK_TPS="0.0"
BEST_DSPARK_ENV=""

# Restore previous state if resuming
# shellcheck disable=SC1090
source "$STATE_FILE" || true

save_state() {
  cat > "$STATE_FILE" <<EOF
BASE_TOKENS=$(printf '%q' "$BASE_TOKENS")
BASE_TPS=$(printf '%q' "$BASE_TPS")
WIN_RAW_LOSSLESS=$(printf '%q' "$WIN_RAW_LOSSLESS")
WIN_RAW_OPTIN=$(printf '%q' "$WIN_RAW_OPTIN")
BEST_DSPARK_TPS=$(printf '%q' "$BEST_DSPARK_TPS")
BEST_DSPARK_ENV=$(printf '%q' "$BEST_DSPARK_ENV")
EOF
}

is_done() {
  local key="$1"
  grep -q "^${key}$" "$OUT/done.keys" 2>/dev/null
}

mark_done() {
  echo "$1" >> "$OUT/done.keys"
}

check_coherence() {
  local log_file="$1"
  # Print a 1-line decoded preview (32-64 tokens) and check for obvious garbage/NaN/empty output
  local text
  text="$(grep -vE '^\[vegajet\]|^sweep\[|^token_ids|^gpuq|tok/s|ms/tok|^---' "$log_file" | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-240 || true)"
  echo "    PREVIEW: ${text:-<empty>}"
  if [[ -z "$text" ]] || echo "$text" | grep -qiE 'nan|inf|fatal|segfault'; then
    echo "NO"
  else
    echo "YES"
  fi
}

float_gt() {
  awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0.0 > b + 0.0) }'
}

preflight() {
  echo "=== [PREFLIGHT] Checking gpuq, amd-smi, binary, and 124-entry HSACO SHA256SUMS ==="
  test -x "$BIN" || { echo "FATAL: missing $BIN"; exit 1; }
  test -d "$PACK" || { echo "FATAL: missing pack $PACK"; exit 1; }
  test -d "$ENGRAM" || { echo "FATAL: missing engram dir $ENGRAM"; exit 1; }
  test -f "$FRSPEC" || { echo "WARN: missing FR-Spec table $FRSPEC"; }

  local gstatus
  gstatus="$(HOME=$HOME gpuq status 2>&1 || true)"
  echo "$gstatus"
  echo "$gstatus" | grep -qi "managed" || {
    echo "FATAL: gpuq is NOT in managed mode. Reboot / clear safety latch first."
    exit 1
  }

  echo "--- gpuq explain --cards 0,1,2 preflight ---"
  local gexp
  gexp="$(HOME=$HOME gpuq explain --cards 0,1,2 2>&1 || true)"
  echo "$gexp" | tee "$OUT/preflight_gpuq.log"
  echo "$gexp" | grep -q '"preflight_passed"' || {
    echo "FATAL: gpuq explain did not return preflight_passed; aborting."
    exit 1
  }

  echo "--- sysfs GPU temperatures ---"
  for c in /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input; do
    [[ -r "$c" ]] || continue
    local dev slot t
    dev="$(dirname "$(dirname "$(dirname "$c")")")"
    slot="$(grep PCI_SLOT_NAME "$dev/uevent" 2>/dev/null || echo unknown)"
    t="$(cat "$c" 2>/dev/null || echo 0)"
    printf "  %-30s edge=%d°C\n" "$slot" "$((t / 1000))"
  done | tee "$OUT/preflight_sysfs.log"

  echo "--- Verifying build-gpu/hsaco/SHA256SUMS ---"
  (cd "$REPO/build-gpu/hsaco" && awk '!/^#/ && NF>=3 {print $1 "  " $3}' SHA256SUMS | sha256sum -c - >/dev/null)
  echo "PREFLIGHT PASS (results dir: $OUT)"
}

# run_arm <stage> <arm> <prompt_kind:prose|code> <extra_env> <extra_cli> <promote_mode:none|lossless|optin|dspark>
run_arm() {
  local stage_name="$1"
  local arm_name="$2"
  local prompt_kind="$3"
  local extra_env_str="$4"
  local extra_cli_str="$5"
  local promote_mode="$6"
  local key="${stage_name}_${arm_name}"
  local log_file="$OUT/${key}.log"

  if is_done "$key"; then
    echo ">>> [$stage_name/$arm_name] already completed (resumed), skipping."
    return 0
  fi

  local prompt_text="$PROSE_PROMPT"
  [[ "$prompt_kind" == "code" ]] && prompt_text="$CODE_PROMPT"

  echo ""
  echo ">>> [$stage_name] Running arm: $arm_name ($prompt_kind)"
  echo "    EXTRA_ENV: ${extra_env_str:-<none>}"
  echo "    EXTRA_CLI: ${extra_cli_str:-<none>}"

  local rc=0
  local tok_file="$OUT/${key}.tokens"
  # shellcheck disable=SC2086
  env "${BASE_ENV[@]}" $extra_env_str \
    gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$BIN" bench "$PACK" --tp 3 --ctx 512 -n 48 --hsaco-dir "$REPO/build-gpu/hsaco" \
    --dump-tokens "$tok_file" --prompt "$prompt_text" $extra_cli_str \
    > "$log_file" 2>&1 || rc=$?

  sleep 4

  local tps="0.0" ms="ERR" parity="N/A" coh="NO" status="FAIL(rc=$rc)" promoted="NO"
  if [[ "$rc" -eq 0 ]]; then
    status="PASS"
    tps="$(grep -Eo '[0-9]+\.[0-9]+ tok/s' "$log_file" | tail -n 1 | awk '{print $1}' || echo "0.0")"
    ms="$(grep -Eo '[0-9]+\.[0-9]+ ms/tok' "$log_file" | tail -n 1 | awk '{print $1}' || echo "N/A")"
    coh="$(check_coherence "$log_file" | tail -n 1)"
    local toks=""
    [[ -f "$tok_file" ]] && toks="$(tr '\n' ' ' < "$tok_file" | sed 's/  */ /g')"
    if [[ "$arm_name" == "v10_baseline" ]]; then
      BASE_TOKENS="$toks"
      BASE_TPS="$tps"
      parity="BASELINE"
      promoted="BASE"
    elif [[ -n "$BASE_TOKENS" && -n "$toks" && "$prompt_kind" == "prose" ]]; then
      if [[ "$toks" == "$BASE_TOKENS" ]]; then
        parity="BIT_EXACT"
      else
        parity="DIFF"
      fi
    fi

    # Fault-tolerant auto-promotion (never stacks failing or regressing toggles)
    if [[ "$coh" == "YES" && "$tps" != "0.0" ]]; then
      if [[ "$promote_mode" == "lossless" ]] && float_gt "$tps" "$BASE_TPS"; then
        WIN_RAW_LOSSLESS="${WIN_RAW_LOSSLESS} ${extra_env_str}"
        promoted="YES(RAW)"
      elif [[ "$promote_mode" == "optin" ]] && float_gt "$tps" "$BASE_TPS"; then
        WIN_RAW_OPTIN="${WIN_RAW_OPTIN} ${extra_env_str}"
        promoted="YES(OPTIN)"
      elif [[ "$promote_mode" == "dspark" ]] && float_gt "$tps" "$BEST_DSPARK_TPS"; then
        BEST_DSPARK_TPS="$tps"
        BEST_DSPARK_ENV="$extra_env_str"
        promoted="YES(BEST_DSPARK)"
      fi
    fi
  else
    echo "    WARN: arm $arm_name failed (rc=$rc) — auto-skipping and continuing ladder."
  fi

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$stage_name" "$arm_name" "$prompt_kind" "$tps" "$ms" "$parity" "$coh" "$status" "$promoted" "$log_file" >> "$SCOREBOARD"
  echo "<<< [$stage_name/$arm_name] status=$status tok/s=$tps ms/tok=$ms parity=$parity coh=$coh promoted=$promoted"
  mark_done "$key"
  save_state
}

stage1() {
  echo "================ STAGE 1: Clean v10 Raw M=1 Baseline ================"
  run_arm "S1" "v10_baseline" "prose" "" "" "none"
}

stage2() {
  echo "================ STAGE 2: Isolated Raw M=1 A/B Promotion ================"
  # Lossless structural toggles (isolated 1-by-1)
  run_arm "S2" "k7_fuse_q_and_wo_q"   "prose" "VJ_DS41_K7_FUSE_Q=1 VJ_DS41_FUSE_WO_Q=1" "" "lossless"
  run_arm "S2" "fuse_boundary"        "prose" "VJ_DS41_FUSE_BOUNDARY=1" "" "lossless"
  run_arm "S2" "fuse_attn_boundary"   "prose" "VJ_DS41_FUSE_ATTN_BOUNDARY=1" "" "lossless"
  run_arm "S2" "fast_misc"            "prose" "VJ_DS41_FAST_MISC=1" "" "lossless"
  run_arm "S2" "router_fused"         "prose" "VJ_DS41_ROUTER_FUSED=1" "" "lossless"
  run_arm "S2" "scratch_alias"        "prose" "VJ_DS41_SCRATCH_ALIAS=1" "" "lossless"
  run_arm "S2" "shard_attn_tp3"       "prose" "VJ_DS41_SHARD_ATTN_TP3=1" "" "lossless"

  # Opt-in W4 / MoE Turbo toggles (isolated 1-by-1; symmetric 33.3/33.3/33.3% 841 GB/s HBM2 — MINIMAX_AUTO disabled)
  run_arm "S2" "woa_w4"               "prose" "VJ_DS41_WOA_W4=1" "" "optin"
  run_arm "S2" "qkv_w4_splitk"        "prose" "VJ_DS41_QKV_W4=1" "" "optin"
  run_arm "S2" "trunk_all_w4"         "prose" "VJ_DS41_TRUNK_ALL_W4=1" "" "optin"
  run_arm "S2" "topp_090"             "prose" "VEGAJET_DS41_TOPP=0.90" "" "optin"
  run_arm "S2" "max_experts_5"        "prose" "VEGAJET_DS41_MAX_EXPERTS=5" "" "optin"
  run_arm "S2" "max_experts_4"        "prose" "VEGAJET_DS41_MAX_EXPERTS=4" "" "optin"
  run_arm "S2" "hybrid_q2_13L"        "prose" "VJ_DS41_HYBRID_Q2_LAYERS=1,3,6,10,11,13,15,19,20,31,37,38,39" "" "optin"

  # Combined winning lossless stack + zero-sync TAG_MRI capture
  run_arm "S2" "winning_lossless_mri" "prose" "${WIN_RAW_LOSSLESS} VJ_DS41_TAG_MRI=1" "" "none"
  # Combined max raw stack (lossless + opt-in winners)
  run_arm "S2" "winning_max_raw"      "prose" "${WIN_RAW_LOSSLESS} ${WIN_RAW_OPTIN}" "" "none"
}

stage3() {
  echo "================ STAGE 3: Max DSpark M=3..6 + Fast Draft + Dedup + Suffix Cascade ================"
  local RAW_WIN="${WIN_RAW_LOSSLESS} VJ_DS41_SCRATCH_ALIAS=1"
  local DSPARK_COMMON="$RAW_WIN VJ_DS41_DSPARK=1 VJ_DS41_VERIFY_DEDUP=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VEGAJET_DSPARK_SHORTLIST=$FRSPEC"

  # Prose sweep: M=3, 4, 5, 6 with calibrated P_MIN=0.55 and 0.65
  run_arm "S3" "prose_dspark_m3_p055" "prose" "$DSPARK_COMMON VEGAJET_DS41_VERIFY=3 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"
  run_arm "S3" "prose_dspark_m4_p055" "prose" "$DSPARK_COMMON VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"
  run_arm "S3" "prose_dspark_m4_p065" "prose" "$DSPARK_COMMON VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.65" "" "dspark"
  run_arm "S3" "prose_dspark_m6_p055" "prose" "$DSPARK_COMMON VEGAJET_DS41_VERIFY=6 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"

  # Code sweep: DSpark M=4 + 2-bit Draft LM Head + W4 MTP + Suffix Cascade (M=6 and M=8..12 chained bursts)
  run_arm "S3" "code_dspark_m4_p055"          "code" "$DSPARK_COMMON VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"
  run_arm "S3" "code_dspark_m4_headq2_w4mtp"  "code" "$DSPARK_COMMON VJ_DS41_DSPARK_HEAD_Q2=1 VJ_DS41_DSPARK_W4_MTP=1 VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"
  run_arm "S3" "code_dspark_m4_lean_q2"       "code" "$DSPARK_COMMON VJ_DS41_DSPARK_HEAD_Q2=1 VJ_DS41_DSPARK_W4_MTP=1 VEGAJET_DSPARK_MAX_EXPERTS=2 VJ_DS41_DSPARK_Q2_EXPERTS=1 VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55" "" "dspark"
  run_arm "S3" "code_dspark_m4_cascade_m6"    "code" "$DSPARK_COMMON VJ_DS41_DSPARK_HEAD_Q2=1 VJ_DS41_DSPARK_W4_MTP=1 VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=6" "" "dspark"
  run_arm "S3" "code_dspark_m4_cascade_m12"   "code" "$DSPARK_COMMON VJ_DS41_DSPARK_HEAD_Q2=1 VJ_DS41_DSPARK_W4_MTP=1 VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12" "" "dspark"
  run_arm "S3" "code_max_turbo_cascade_m12"   "code" "${WIN_RAW_OPTIN} $DSPARK_COMMON VJ_DS41_DSPARK_HEAD_Q2=1 VJ_DS41_DSPARK_W4_MTP=1 VEGAJET_DS41_VERIFY=4 VEGAJET_DSPARK_P_MIN=0.55 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12" "" "dspark"
}

stage4() {
  echo "================ STAGE 4 (LAST): Fixed VJ_DS41_FAST_PREFILL=1 M=16 ================"
  run_arm "S4" "fast_prefill_m16" "prose" "VJ_DS41_FAST_PREFILL=1 VJ_DS41_PREFILL_M=16 VJ_DS41_SCRATCH_ALIAS=1" "--prefill-chunk 256" "none"
}

export_best_env() {
  cat > "$BEST_ENV_FILE" <<EOF
# Auto-generated by READY_POST_REBOOT.sh on $(date -Iseconds)
# Source this file before running vegajet on DeepSeek-V4.1-Flash-1214 (40L Recipe D + Engram)
export VEGAJET_VRAM_ARENA_GIB=30.5
export VJ_DS41_WOA_FP8=1
export VJ_DS41_WOA_TP3=1
export VJ_DS41_ENGRAM_DIR="$ENGRAM"
export VJ_DS41_ENGRAM_T0=1
export VJ_DS41_FUSE_QKV=1
export VJ_DS41_FUSE_ROPE_RING=1

# Winning Raw M=1 lossless + opt-in toggles (baseline=${BASE_TPS} tok/s)
export DS41_BEST_RAW_LOSSLESS="${WIN_RAW_LOSSLESS}"
export DS41_BEST_RAW_OPTIN="${WIN_RAW_OPTIN}"

# Winning DSpark + Suffix Cascade toggles (best=${BEST_DSPARK_TPS} tok/s)
export DS41_BEST_DSPARK_ENV="${BEST_DSPARK_ENV}"
EOF
  chmod +x "$BEST_ENV_FILE"
  echo "Exported winning env sets -> $BEST_ENV_FILE"
}

print_scoreboard() {
  echo ""
  echo "=========================================================================="
  echo " POST-REBOOT SCOREBOARD ($SCOREBOARD)"
  echo "=========================================================================="
  column -t -s $'\t' "$SCOREBOARD" || cat "$SCOREBOARD"
  export_best_env
}

case "$STAGE" in
  preflight) preflight ;;
  1) preflight; stage1; print_scoreboard ;;
  2) preflight; stage1; stage2; print_scoreboard ;;
  3) preflight; stage3; print_scoreboard ;;
  4) preflight; stage4; print_scoreboard ;;
  all) preflight; stage1; stage2; stage3; stage4; print_scoreboard ;;
esac
