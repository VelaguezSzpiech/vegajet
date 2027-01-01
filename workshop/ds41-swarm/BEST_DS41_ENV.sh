#!/usr/bin/env bash
# OUTDATED (marked 2026-12-22). Do not run or source this file as it is.
# It names the pack v4.1-flash-1214-recipe-d, which was deleted on 2026-12-20 to make room for Engram on the NVMe.
# In use now: $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq
# Engram now: $MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
# Do not just swap the pack path: the flags below were tuned for recipe-d and may not suit giga-fitq.
# SPDX-License-Identifier: AGPL-3.0-only
# Verified DeepSeek-V4.1-Flash-1214 (40L Recipe D + External Engram) Best Config
# Rig: 3x AMD Instinct MI50 (gfx906, symmetric 1140 MHz / ~841 GB/s HBM2 = 2.52 TB/s, TP=3, 33.3/33.3/33.3%)
# Tag: verified-ds41-integrated (branch feat/ds41-1214-v25)
#
# NOTE: All 100% lossless Raw M=1, Batched Verify (M=2..6), and DSpark straight-draft
# winners are now PROMOTED ON BY DEFAULT in cli/bench.cpp for DS4.1 packs (overwrite=0;
# any explicit =0 overrides; set VJ_DS41_NO_DEFAULTS=1 to opt out).
# Source this file for explicit/reproducible env launches.

export HOME="${HOME:-$HOME}"
export VJ_ALLOW_GPU=1
export VEGAJET_VRAM_ARENA_GIB=30.5

export VJ_DS41_REPO="/srv/dev-bulk/vj-ds41-swarm/repo"
export VJ_DS41_BIN="$VJ_DS41_REPO/build-gpu/vegajet"
export VJ_DS41_HSACO_DIR="$VJ_DS41_REPO/build-gpu/hsaco"
export VJ_DS41_PACK="$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d"
export VJ_DS41_ENGRAM_DIR="$MNT/h/models-engram/deepseek-v4.1-flash-1214"
export VJ_ENGRAM_HASH_TABLES="$VJ_DS41_REPO/tests/data/engram_hash_tables.bin"
export VJ_DS41_SHORTLIST="/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin"

# --- 1. Promoted 100% Lossless Raw M=1 Spine (65.25 tok/s prose / 60.29 tok/s chat C++20, 597 dispatches) ---
export VJ_DS41_ENGRAM_T0=1
export VJ_DS41_ENGRAM_ASYNC_STAGE=1
export VJ_DS41_WOA_FP8=1
export VJ_DS41_WOA_TP3=1
export VJ_DS41_WOA_37V=0
export VJ_DS41_K7_MOE=1
export VJ_DS41_ROUTER_DPP=1
export VJ_DS41_TRUNK_GEMV=1
export VJ_DS41_TRUNK_ULTRA=1
export VJ_DS41_HC_FUSED=1
export VJ_DS41_ROUTER_GEMV=1
export VJ_DS41_RMS_QUANT=1
export VJ_DS41_CSA_SPLITKV=1
export VJ_DS41_CSA_OLORA_ULTRA=1
export VJ_DS41_RMS_PAIR=1
export VJ_DS41_RMS_PAIR_FAST=1
export VJ_DS41_HC_PRE_FAST=1
export VJ_DS41_K7_HC_POST=1
export VJ_DS41_RING_FUSE=1
export VJ_DS41_ROPE_FUSE=1
export VJ_DS41_FUSE_QKV=1
export VJ_DS41_FUSE_ROPE_RING=1
export VJ_DS41_FAST_HEAD=1
export VJ_AQL_PREBAKED=1
export VJ_FAST_LOAD_THREADS=4
export VJ_DS41_K7_FUSE_Q=1
export VJ_DS41_FUSE_WO_Q=1
export VJ_DS41_FUSE_BOUNDARY=1
export VJ_DS41_FAST_MISC=1
export VJ_DS41_SHARD_ATTN_TP3=1
export VJ_DS41_TRUNK_ALL_W4=1
export VJ_DS41_SCRATCH_ALIAS=1
export VJ_DS41_ZERO_VM_BLOCKS=1
export VJ_DS41_HC_MEGA=1
export VJ_DS41_OLORA_W4_V2=1
export VJ_DS41_HC_PRE_V2=1
export VJ_DS41_CSA_FAST=1
export VJ_VRAM_KERNARG=1
export VJ_DS41_RAW_SOL_V2=1
export VJ_DS41_SHARD_ENGRAM_KV=1
export VJ_DS41_RAW_FAST_REPLAY=1
export VJ_DS41_RAW_WOB_AR_OVERLAP=1

# --- 2. Promoted 100% Lossless Batched Verify + Suffix Cascade Stack ---
# Live 40L result: M=6 47.36 ms/step (126.7 tok/s verify-only), 111.57 tok/s end-to-end pure lossless (-n 192), 0 faults.
export VEGAJET_DS41_VERIFY=6
export VEGAJET_SPEC_CASCADE=1
export VEGAJET_SPEC_CASCADE_MAX=12
export VJ_DS41_FAST_VERIFY=1
export VJ_DS41_VERIFY_REG_TILE=0
export VJ_DS41_VERIFY_MOE_V2=1
export VJ_DS41_VERIFY_HOST_FAST=1
export VJ_DS41_VERIFY_DENSE_V3=1
export VJ_DS41_VERIFY_GU_WOA_V3=1
export VJ_DS41_VERIFY_GU_V5=1
export VJ_DS41_VERIFY_AR_POST_SPLIT=1
export VJ_DS41_VERIFY_BATCH_ATTN=1
export VJ_DS41_VERIFY_BATCH_ATTN_LONG=1
export VJ_DS41_VERIFY_ROUTER_V2=1
export VJ_DS41_VERIFY_DOWN_V3=1
export VJ_DS41_VERIFY_HEAD_BATCH=1
export VJ_DS41_VERIFY_QKV_DUAL=1
export VJ_DS41_VERIFY_PMC_KILL=1
export VJ_DS41_VERIFY_MACRO_FUSE=1
export VJ_DS41_VERIFY_AR_V5=1

# --- 3. Opt-In Neural DSpark (uncomment to arm 3-stage mtp.0/1/2 drafter: 6.88 ms/submission, 0 VM blocks) ---
# export VJ_DS41_DSPARK=1
# export VJ_DS41_DSPARK_FAST_DRAFT=1
# export VJ_DS41_DSPARK_STRAIGHT=1
# export VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST"
# export VEGAJET_DS41_VERIFY=4

# --- 4. Opt-In LuckySpec CoPrune (default OFF=0; only useful on high-unique M=6 verify windows) ---
# export VJ_DS41_VERIFY_COPRUNE=1
# export VJ_DS41_COPRUNE_KMIN=2
# export VJ_DS41_COPRUNE_MAX_UNIQUE=10

# --- 5. Explicitly Disabled / Rejected / Quarantined Toggles (DO NOT ENABLE) ---
export VJ_DS41_MINIMAX_AUTO=0        # Symmetric 841/841/841 GB/s cards
export VJ_DS41_VERIFY_GU_V4=0        # Regressed +1.09 ms (48V + 12.7 KB LDS vs GU_V5 38V + 1.5 KB LDS)
export VJ_DS41_HEAD_Q2_SCREEN=0      # Regressed +0.67 ms on M=6
export VJ_DS41_RAW_ROUTER_136_V2=0   # Regressed -3.9 tok/s raw
export VJ_DS41_TRUNK_B_V2=0          # Regressed -2.1 tok/s raw
export VJ_DS41_K7_V3=0               # Regressed -5.2 tok/s raw (broke 45.6 KB LDS staging)
export VJ_DS41_VERIFY_BATCH_BOUNDARY=0 # Regressed +54.8 ms (global atomic grid_join)
export VJ_DS41_VERIFY_BATCH_ROUTER=0 # Replaced by VJ_DS41_VERIFY_ROUTER_V2=1
export VJ_DS41_FAST_PREFILL=0        # BAR0 hang fixed (0 faults), but needs W4/HC_MEGA parity update before promotion
export VJ_DS41_FUSE_ATTN_BOUNDARY=0  # Quarantined
export VJ_DS41_ROUTER_FUSED=0        # Quarantined
export VJ_DS41_DSPARK_Q2_EXPERTS=0   # Quarantined
