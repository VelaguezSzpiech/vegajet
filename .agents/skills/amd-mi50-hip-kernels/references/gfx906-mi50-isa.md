---
name: gfx906-mi50-isa
description: "MI50 (gfx906 / Vega 20) kernel laws: register and L1I limits, unified vmcnt hazards, Wave64 DPP reductions, native INT4/DP4A rules, occupancy/PMC floors, and offline ISA gates for VegaJet."
---

# MI50 (`gfx906` / Vega 20) Kernel Laws

Target: 3x AMD Instinct MI50 (`gfx906`, 60 CUs, Wave64, HBM2, no MFMA/BF16 ALU, ~63 ops/B ridge, 8 MB L2/card).

## Offline ISA and ABI Gates
- Qualify on TheRock 7.12; ROCm 6.4.1 spills scratch where 7.12 gets 0 B.
- **Mandatory fail-closed gate before silicon:** Run `vj_strict_gate.py --max-vgpr <N> --src <hip> <hsaco>` **without `--audit`** (and verify 3-col `SHA256SUMS`) before ANY `.hsaco` reaches `evald`, `resident_benchd`, or `--serve-socket`. `--audit` is diagnostic-only and does not fail-close; run it separately for `x4/wait`, load-use distance, and drain hazards.
- Gate enforces: `vgpr_count <= 48`, `.private_segment_fixed_size == 0` (authoritative zero-spill check; `vgpr_spill_count` can be omitted when 0), `.text < 24,576 B` (keep hot fused kernels `< 16 KiB` to avoid L1I cliff), `lds_dword == 0`, no flat ops (`address_space(1)`/MUBUF avoids double-queue `s_waitcnt`), no dequant-loop `v_mul_lo_u32`, `s_bfe_i64 == 0`, ELF `hidden_block_count_x == kernarg_bytes`, and bans untracked inline-asm loads and manual `s_waitcnt vmcnt(>0)`.
- Target `<= 40` VGPRs (6 waves/SIMD) for streaming GEMV/MoE/head kernels; fail above 48. Tiled GEMM may use up to 64. Near-24 KiB `.text` thrashes L1I.
- Per-WG LDS limit is 16,384 B for 4 WGs/CU. Verify kernels have a tighter 12 KiB cliff: `kVerifyMaxM=6` grew LDS to 16.1 KiB and lost 2.5 ms/step even at M=3. Keep lean M<=4 verify separate from M=5..12 paths.

## Unified `vmcnt` and Inline-asm Hazard
- gfx906 has one `vmcnt` counter and no separate `vscnt`: `vmcnt(0)` also waits on prior row stores. Drain stores at loop entry, then use controlled waits inside the loop.
- LLVM cannot track waits for untracked inline-asm loads. Use `__builtin_amdgcn_raw_buffer_load_b128`/`b16` with bounded unrolling so `SIInsertWaitcnts` inserts exact dependencies.

## Execution, Occupancy, PMC, and Barrier Rules
- **Double Occupancy Trap (`SQ_WAVES >= 240` AND no 40-Wave/CU cliff):** Never drop streaming GEMVs/attention below ~240 waves (4 waves/CU: `208->52` lost `-24%`, `raw_dual_v3` lost `0.87x`, `raw_csa_v3` lost `0.58-0.75x`). Conversely, **never hit 40 waves/CU (`<=24 VGPR`, 10 waves/SIMD)** — HBM2 collapses to `192 GB/s` (dropping 1 wave to 39 via `1,664 B` LDS pad or targeting **5–6 waves/SIMD, `<=40–48 VGPR`** jumps `2.3x`).
- **LDS bank-conflict triage (`rocprofv3`):** Small `SQ_LDS_BANK_CONFLICT` (`<6K` across 60–240 waves) is noise; only massive conflicts (`>50K`, e.g., `646K -> 5K` on `down_v5_m12` saving `-0.53 ms`) justify padding/layout rewrites.
- Prefer Wave64 DPP/shuffle reductions and bitonic top-k over `ds_bpermute`/LDS round-trips. Pack 8–16 lanes/row when `K <= 1024` with 2-deep `uint4` prefetch (`<=39` VGPR, `2.05x` faster).
- Use native zero-LUT `v_dot8_i32_i4` and XOR-8 `(w ^ 0x88888888) - 8*sum(x)`; register-shuffle NF4 LUTs are slower.
- Tag streaming weights `glc+slc=1`; keep activations and barrier flags L2-cached. Software L2 prefetch in GEMV/MoE regresses; deep-queued one-pass loads win. Never place `asm volatile("" ::: "memory")` inside inner dot loops (`x4/wait` drops `2.75 -> 1.56`).
- A persistent multi-WG grid barrier needs `__threadfence()` before arrival and `buffer_wbinvl1` after release (else 1/4 non-determinism). Keep FP32 `rsqrt` when eps is tiny (`1e-20`). Do not pass lane-dependent offsets through `readfirstlane`.
- Zero-atomic split-AR law: never use `grid_join` global atomics (`+54.8 ms`) or trap compute grids at 40 BAR0 tiles (`1024` threads/WG leaves 20/60 CUs idle). Split heavy compute (`160` WGs x `256` threads, 6-wave) into L2 partials + dedicated BAR0 `ar_post` kernel (`-10.5 ms` `wo_b`, `-4.9 ms` MoE down).
- On MoE GU verify, `38V / 1.5 KB` LDS + 2-deep prefetch + fused Gate+Up (`GU_V5`/`pmc_gu12`) beats `48V / 12.7 KB` LDS staging (`GU_V4`) by `4.5 ms/step`.
