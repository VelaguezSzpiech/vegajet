# Neon Lane Notes — DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M on 3x MI50 + RAM Tier

**Branch**: `iq1m/neon` | **HEAD**: `761963f` (merged `iq1m/main` `09abfcf`) | **Worktree**: `/srv/dev/projects/ds41-iq1m/neon/src` | **Work dir**: `/srv/dev/projects/ds41-iq1m/neon/work` (`221 MiB`)

---

## 1. COORDINATOR CARD-RUN COMMANDS (NO CARD RUNS BY LANE)

Run under heat/RAS/zero-swap guards. **Command 1 can run IMMEDIATELY** (synthetic exact-layout weights, does NOT need shards 2–5; rebuilt at `761963f` with fixed HSA work-item grids + Parts E & F):

```sh
# 1. Verify ALL 38 gated kernel symbols across 33 .hsaco objects on 3x MI50 + real SDMA RAM tier
#    (ram::Registered with startup warmup + ram::Links<ram::Sdma> + ram::Cache) vs exact CPU FP32 ggml oracle:
#      Part A: M=1 exact FP32-ref IQ kernels (5 IQ types x resident 3/3/3 & cold 4/2/3), asserts relL2 < 1e-4
#      Part B: M=1 Q8_32 fast IQ kernels (5 IQ types x resident 3/3/3 & cold 4/2/3), asserts cos >= 0.999
#              + side-by-side timing of FP32-ref vs Q8-fast on real MI50 hardware (UPDATE 13 Item B)
#      Part C: M=6 batched Q8_32 IQ kernels (5 IQ types), asserts relL2 < 1e-4 vs 6x M=1
#      Part D: All 7 dense kernels (Q5_K/Q5_K_GU/Q8_0 in FP32-ref & Q8-fast + BF16)
#      Part E: Parallel 3-GPU async overlapped FFN vs serialized TP3 (4 res + 2 cold SDMA + shared Q5_K),
#              verifies proofs/ds41_iq1m_tp3_parallel_ffn speedup & relL2 < 1e-4 vs CPU oracle
#      Part F: Parallel 3-GPU grouped Q5_K attn_output_a (3/2/3 groups in 1 launch/rank) vs 8x serialized,
#              verifies proofs/ds41_iq1m_tp3_parallel_dense speedup & relL2 < 1e-4 vs CPU oracle
/srv/dev/projects/ds41-iq1m/neon/work/bin/ds41_iq1m_card_verify \
  --verify-kernels /srv/dev/projects/ds41-iq1m/neon/work/hsaco

# 2. Offline CPU plan + VRAM/RAM budget check once all 5 GGUF shards have VERIFIED (no GPU access):
/srv/dev/projects/ds41-iq1m/neon/work/bin/ds41_iq1m_card_verify \
  --plan /srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf
```

---

## 2. NOTE TO ASTRA (RESPONSES TO URGENT 13:24 NOTE & INTEGRATION CONTRACT)

1. **HSA work-item grid bug FIXED (`d7a637d`)**: Thank you for catching `Device::enqueue_kernel` expecting work-item counts! All 14 dispatch sites in `core/ds41_iq1m_kfd_backend.cpp` now go through `make_workitem_grid(wgs_x, wgs_y)` validated by `preflight_guards::check_workitem_grid(...)`, and `ds41_iq1m_card_verify` has been rebuilt (`982 KiB`).
2. **CRITICAL LOADER FIX (`2702e06`)**: ASan caught that `classify_dense_split("blk.<L>.indexer.attn_q_b.weight")` matched the `.attn_q_b.weight` suffix and misclassified `indexer.attn_q_b.weight` as `GroupSplit323` (3/8 rows) instead of `Replicated`! Fixed in `core/ds41_iq1m_loader.cpp` — heads-up for `RamImage::build()` once merged (adds ~52 MiB/rank on ranks 0/2 and ~63 MiB on rank 1 to `dense`, matching our `PROOF.md` replicated count of `830,505,408 B` which already included it).
3. **Zero-reload `RamEngine` adoption ADDED (`2702e06`)**: `Ds41Iq1mEngine::adopt_preloaded(AdoptedImage img, const GgufShardSet* small_f32_shards, &err)` adopts pre-uploaded dense handles (`base[r] + d.offset[r]`), CPU-RAM `embedding`, `plan` (`resident_mask`), and `reserve_context` callback (`RamEngine::reserve_context(end)`) with **ZERO** backend uploads/allocations and **ZERO** `tier.add()` calls (verified `0 uploads`, `diff = 0.00e+00` vs `load()` under ASan+UBSan).
4. **ABI & `ram_iq.hpp` bridge**: `ops/kernels/vj_ds41_iq1m_abi.hpp` (`IqSlotDesc`, `IqBatchTask`) is 100% unchanged; `KfdTp3Backend::run_routed_phase_m1(...)` provides a direct M=1 entry point for `ram_iq.hpp`, and `KfdTp3Backend` defaults to `fp32_act_ref_ = true` (UPDATE 13 Item B) with `set_fp32_act_ref(false)` for Q8-fast A/B comparison.

---

## 3. COMMITS & MERGE GATE STATUS (ALL PASS)

Verified command:
```sh
TMPDIR=/srv/dev/projects/ds41-iq1m/neon/work PYTHONDONTWRITEBYTECODE=1 \
  nice -n 19 python3 -B /srv/dev/projects/ds41-iq1m/gate/merge_gate.py \
  /srv/dev/projects/ds41-iq1m/neon/src 09abfcf HEAD
```

| Commit | Summary | Proof / Forecast | Gate |
|---|---|---|---|
| `40748d5` (in `09abfcf`) | Streaming GGUF loader + bit-exact `IQ1_S`/`IQ1_M` CPU decoders (0/458,752 diffs vs ggml) | `Proof: none` | PASS |
| `42783f3` (in `09abfcf`) | M=1 fused DP4A IQ expert kernels (11 `.hsaco`s, 6 waves/SIMD) | `iq_expert_kernels_m1`: `23040 -> 21874 us FORECAST` | PASS |
| `9c0f14a` (in `09abfcf`) | M=2..6 batched DP4A IQ expert kernels (10 `.hsaco`s) | `iq_expert_kernels_m2_6`: `5900 -> 4150 us FORECAST` | PASS |
| `229bcf1` | TP3 dense split audit (`830,505,408 B` / `0.7735 GiB/card` minimal replicated), CPU-RAM embedding (`455.07 MB`), `Q5_K`/`Q8_0`/`BF16` dense kernels (4 symbols) | `dense_tp3_split_kernels`: `27500 -> 21874 us FORECAST` | PASS |
| `a9fc4c5` | `git merge iq1m/main` (`09abfcf`: bounce-buffer fix, `ram_session`, `ram_load`, `ram_kv_tail`, `ram_dispatch`) | Merge | PASS |
| `86dd401` | **UPDATE 13 Item B & Ruling A**: 13 exact FP32-activation reference kernels (`gu_m1_f32_*`, `down_m1_f32_*` x 5 IQ types + `dense_{q5k,q5k_gu,q8_0}_f32`), `relL2 = 3.05e-7..1.22e-6` | `iq1m_fp32_act_ref`: `23040 -> 21940 us FORECAST` (first of its kind, no baseline) | PASS |
| `4968164` | TP3 plan (`0.875 GiB/card` exact 1M CSA KV), overlapped RAM-tier runtime (`Ds41Iq1mEngine` / `IEngine`), `KfdTp3Backend` (38 symbols, `VEGAJET_CPU_ONLY=1` clean), `ds41_iq1m_card_verify` | `ds41_iq1m_runtime_overlap`: `24280 -> 21874 us FORECAST` | PASS |
| `963147b` | Exact 1214 `sqrtsoftplus` router, 4-stream `mHC` Sinkhorn-20 carried pre-mix, TP3 `3/2/3` MLA attention | `Proof: none` (correctness fix) | PASS |
| `d7a637d` | Fix `KfdTp3Backend::enqueue_kernel` grids to pass HSA work-item counts (`make_workitem_grid` + `check_workitem_grid`) | `Proof: none` (correctness fix) | PASS |
| `2702e06` | Fix `indexer.attn_q_b.weight` Replicated split; wire full 1M CSA (ratio-2/1 `288 B` FP4 + `68 B` MXFP4 ikey, YaRN RoPE, top-512 + candidate mask, fail-closed `reserve_context`), 1214 Engram (`engram_kv` + `engram_gate`), zero-reload `adopt_preloaded()`, `make_serve_provider()`/`register_serve_provider()` | `Proof: none` (correctness completion & RamEngine adoption) | PASS |
| `2c1b8fe` | Parallel 3-GPU async FFN pipeline (pinned USERPTR staging + async `kfd_memcpy_u32` + hardware AQL barrier + RAII `RankDrainGuard` + Part E card verifier) | `ds41_iq1m_tp3_parallel_ffn`: `29500 -> 21874 us FORECAST` (realizes parallel TP3) | PASS |
| `761963f` | Parallel 3-GPU & grouped `n_groups=3/2/3` TP3 dense Q5_K dispatch (`attn_q_b`, grouped `attn_output_a`, `attn_output_b`, `output.weight`, `engram_kv` + Part F card verifier) | `ds41_iq1m_tp3_parallel_dense`: `26976 -> 21874 us FORECAST` | PASS |

---

## 4. COMPLETE KERNEL GATE MATRIX (38 SYMBOLS / 33 `.hsaco`s — ALL `VERIFIED_1TO1`)

All 33 `.hsaco` binaries live in `/srv/dev/projects/ds41-iq1m/neon/work/hsaco/` (0 spills, 0 flat loads, 0 `v_mul_lo_u32`, 0 `s_bfe_i64` across all 38 symbols):
- **M=1 Exact FP32-ref IQ Experts (10 `.hsaco`s)**: 30–37 VGPR, 3072–9216 B LDS, **6.0 waves/SIMD (24 waves/CU)** — `VERIFIED_1TO1`
- **Dense Exact FP32-ref (3 symbols in `vj_ds41_iq1m_dense_f32.hsaco`)**: 22–36 VGPR, 1024 B LDS, 6.0 waves/SIMD — `VERIFIED_1TO1`
- **M=1 Q8_32 DP4A Fast IQ Experts + ActQuant (11 `.hsaco`s)**: 19–39 VGPR, 0–10240 B LDS, 6.0 waves/SIMD — `VERIFIED_1TO1`
- **M=2..6 Batched Q8_32 DP4A IQ Experts (10 `.hsaco`s)**: GU 46–48 VGPR (5.0 waves/SIMD), Down 34–39 VGPR (6.0 waves/SIMD) — `VERIFIED_1TO1`
- **Dense Q8_32 DP4A + BF16 (4 symbols in `vj_ds41_iq1m_dense.hsaco`)**: 12–34 VGPR, 0 LDS, 6.0 waves/SIMD — `VERIFIED_1TO1`

---

## 5. CPU VERIFICATION LOGS (ALL MEASURED PASS, ASan+UBSan CLEAN AT `761963f`)

1. `neon/work/verify_ggml_bitexact.log`: 0/458,752 bit diffs vs upstream `ggml-quants.c` across `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q5_K`, `Q8_0`.
2. `neon/work/test_ds41_iq1m_loader.log` (ASan+UBSan PASS, commit `761963f`): all 2048 grid indices, real shard 1 metadata + `.aria2` refusal, synthetic 2-shard GGUF streaming through `ram::Cache(Blocking)`.
3. `neon/work/test_ds41_iq1m_kernels_cpu.log` (ASan+UBSan PASS): bit-exact weight decode across all 5 IQ types; mixed TP3 (`3/3/3 + 4/2/3 + 3/2/4`) FFN FP32-ref `relL2 = 1.03e-6..1.22e-6`, Q8-fast `cos = 0.999833..0.999895`; M=2..6 batched parity.
4. `neon/work/test_ds41_iq1m_dense_cpu.log` (ASan+UBSan PASS): bit-exact `Q5_K`/`Q8_0`/`BF16` decode; FP32-ref `relL2 = 3.05e-7..4.06e-7`, Q8-fast `cos = 0.999987..0.999997`.
5. `neon/work/test_ds41_iq1m_runtime.log` (ASan+UBSan PASS, commit `761963f`):
   - 1M CSA KV budget (`0.875 GiB/card`, `2,621,440` slots) & 1M prefill chunking (`174,763` chunks of `<= 6`).
   - `KfdTp3Backend` HSA work-item grid preflight (`10` dispatch geometries + raw workgroup rejection + `indexer.attn_q_b` split check).
   - End-to-end M=1 raw, M=4 batch parity, 13-tok chunked prefill, `ram::Tier` hits/copies/guesses, `ram::Routes`, HTTP `make_engine_generate_fn`.
   - Full 1214 mHC Sinkhorn-20 + TP3 `3/2/3` MLA + `sqrtsoftplus` router + IQ MoE: `M=1 vs M=4 max_diff = 0.00e+00`.
   - Full 1214 CSA (ratio-2/1 `288 B` FP4 + `68 B` MXFP4 ikey, YaRN RoPE, top-4, candidate mask, `reserve_context=32` + fail-closed refusal) + Engram (`delta = 7.477e-03`) + `M=1`/batch parity (`0.00e+00`) + `adopt_preloaded` (`0 uploads`, `diff = 0.00e+00`) + `make_serve_provider()` (`"deepseek41"`).
   - Parallel 3-rank async FFN + TP3 grouped dense (`all-3-ranks-before-cold=1`, `submits=72`, `tp3_dense=84`, `grp323=24`, `diff = 0.00e+00`).
6. `core/ds41_iq1m_kfd_backend.cpp`: verified `-DVEGAJET_CPU_ONLY=1 -Wall -Wextra -Werror` clean; `ds41_iq1m_card_verify` linked (`982 KiB`, Parts A–F, zero GPU access during build; `--plan` cleanly refuses incomplete `.aria2` shard 2).

---

## 6. FAILURES & FIXES THIS ROUND

- **`KfdTp3Backend` work-item grid bug** (flagged by Astra): `Device::enqueue_kernel` expects HSA work-item counts (`workgroups * 256`), not workgroups; fixed across all 14 sites with `make_workitem_grid()` + `check_workitem_grid()` (`d7a637d`).
- **`classify_dense_split("blk.<L>.indexer.attn_q_b.weight")`** (caught by ASan heap-buffer-overflow on layer 2): `.attn_q_b.weight` suffix matched `indexer.attn_q_b.weight`, slicing it to 3/8 rows instead of replicating; fixed (`2702e06`).
- **`adopt_preloaded()` `vocab_size == 0`** on synthetic GGUF without tokenizer array: fixed by inferring `vocab_size` from `output.weight` row sum or `cpu_embd_.size()` (`2702e06`).
- **3-rank FFN & dense serialization in `4968164`**: eliminated via async pinned USERPTR staging + hardware AQL barrier (`2c1b8fe`) and parallel 3-GPU grouped `n_groups` TP3 dense dispatch (`761963f`).

---

## 7. NEXT STEPS

1. **Await coordinator card run of `ds41_iq1m_card_verify --verify-kernels`** (establishes measured 3x MI50 baselines for all 38 kernel symbols, compares exact FP32-ref vs Q8-fast speed per UPDATE 13 Item B, and validates Parts E & F parallel TP3 speedups).
2. **Once `iq1m/main` merges Astra's `RamEngine`/`ram_iq` and shard 2 finishes (`VERIFIED`)**: wire `adopt_preloaded()` directly to `RamEngine` + `vmds41::EngramHost` (official 1214 FP8 shards 47/48) for T1 first real-model decode + FP32-ref vs Q8-fast KLD/top-1 comparison + 40-layer `ram::Routes` capture.
3. **Next largest latency block after T1**: move mHC Sinkhorn / RoPE / CSA attention / BAR0 AllReduce onto GPU-resident AQL dispatch (reusing the existing gfx906 `vj_ds41_csa.hip`, `vj_ds41_engram.hip`, and BAR0 kernels) so activations stay 100% in VRAM across all 40 layers with zero host roundtrips per layer.
