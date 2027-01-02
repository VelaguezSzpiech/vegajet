# DeepSeek-V4.1-Flash-1214 — Morning Handoff (Overnight Safe Mode)

- **Repo & Branch:** `/srv/dev-bulk/vj-ds41-swarm/repo` (`feat/ds41-1214-v25` @ `dc20445`)
- **Prebuilt GPU Tree (TheRock 7.12, `SHA256SUMS` ready):** `/srv/dev-bulk/vj-ds41-swarm/lanes/sonnet-woa-fp8-and-40l-fit/work/build-gpu`
- **Verified 40L Recipe D Pack:** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d` (`87.948 GiB`, `--verify-index` + `--verify-pack` `0.991125` cosine, `209 GiB` free on `$MNT/ai-active`)
- **Verified Engram Shards 47–48:** `$MNT/h/models-engram/deepseek-v4.1-flash-1214/` (`203.07 GB`, byte-verified `OK=True`, `192/192` bit-exact `io_uring O_DIRECT` parity)
- **Rig Status:** `gpuq status` = `managed`, `[0, 1, 2]` idle, `45–49 °C` HBM, `0` UE / `0` DE ECC, `52 GiB` host RAM free.

## 1. First Morning Command: Bounded 40L Recipe D + Real Engram Raw M=1 Baseline + MRI
Now that native FP8 `wo_a` (`VJ_DS41_WOA_FP8=1`) cuts Rank 0 VRAM from `31.755` -> **`30.506 GiB`** (`test_ds41_40l_vram_fit` PASS with `301 MiB` free at `30.8 GiB`), run:

```bash
WDIR=/srv/dev-bulk/vj-ds41-swarm/lanes/sonnet-woa-fp8-and-40l-fit/work
BDIR="$WDIR/build-gpu"
HOME=$HOME VJ_ALLOW_GPU=1 gpuq run --cards 0,1,2 --wait 30 --max-sec 300 --purpose ds41-40l-baseline-fp8woa -- \
  env VEGAJET_HSACO_DIR="$BDIR/hsaco" \
      VEGAJET_VRAM_ARENA_GIB=30.8 \
      VJ_DS41_WOA_FP8=1 \
      VJ_DS41_DSPARK=0 \
      VJ_DS41_ENGRAM=1 \
      VJ_ENGRAM_HASH_TABLES="$WDIR/tests/data/engram_hash_tables.bin" \
      VJ_RANK_MRI=1 \
      VJ_SUBPHASE_MRI=1 \
      VJ_VM_OP_PROFILE=1 \
      "$BDIR/vegajet" bench $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d \
      --tp 3 --raw --prompt "The capital of France is" --n-predict 32 --sweep 3
```

## 2. Calibrated Simulator Targets (`calibrated_ds41_sim.py`, `±5%` gate)
- **Raw M=1 Decode:** `113.7 tok/s` (`8.79 ms`, Gen2 `--trunk-w4` + LRU) -> `131.6 tok/s` (`7.60 ms`, + subwave + PW-24)
- **DSpark M=6 (`tau=3.5–4.0`):** `173.2–198.0 tok/s` -> `212.5–242.8 tok/s` (+ 32K FR-Spec + LRU; `273.2` @ `tau=4.5`)
- **Prefill (`pp512..pp32768`, Full Stack):** `1,982–1,989 tok/s` cold (`19,851 tok/s` @ 90% Radix prefix hit)

## 3. Staged Offline Wave-1 Optimization Suite (All `vj_strict_gate.py --max-vgpr 64` PASS)
| Lane | Commit / Artifact | What It Delivers |
|---|---|---|
| `w1-moe-k7-q3-opus-spec` | `ddab3f1` (`vj_ds41_k7_moe.hip`) | Unified `k=7` Q3+W4 MoE (`38V`/`47V`, `tile_rows=88`, `direct_push_3()`, `7.78e-8` CPU parity) |
| `s0g-dpp-router-384` | `86827ca` (`vj_ds41_router_dpp.hip`) | Wave64 DPP bitonic 384/top-6 (`34V`) & 128/top-3 (`22V`) router (`0` ID mismatches / 9,936 slots) |
| `w1-prefill-and-splitkv-port` | `ab35a27` (4 `.hsaco`, 14 kernels) | Q8 GEMM (0 flat), 7-WG Split-KV V=K MLA (`42V`), Flash-MLA prefill (`43V`), grouped Q3+W4 MoE prefill (`59V`) |
| `w1-dspark-verify-m4-m6` | `2d84354` (`vj_ds41_verify_m.hip`) | Separated `M<=4` (`6.9/9.9 KB` LDS `<=12 KB`) vs `M=5..6` (`10.4/14.8 KB` LDS) verify + wave-ballot dedup |
| `s0f-frspec-ds41-table` | `ds41_fr_spec_32k.bin` | Real English+Code+Tool 32K FR-Spec table (`10944/10944/10880` TP=3, 98–99% held-out coverage) |
| `s0c-dspark-golden-lower` | `dspark_golden.npz` + `verify_dspark_parity.py` | 77/77 bit-exact (`relL2=0.0`) DSpark golden from real shards 44–46 via unmodified `model.py` |
| `s0d-w30-w31-gate-bench` | `cf8c1a6` (`tests/bench_op_ds41.cpp`) | Tier-1 single-card DS41 microbench + 10/10 gated `w30`+`w31` kernels |
