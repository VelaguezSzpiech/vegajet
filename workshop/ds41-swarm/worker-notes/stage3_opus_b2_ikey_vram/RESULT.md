# Stage 3 / Amendment B2: MXFP4 indexer keys + DSpark Q2 VRAM budget (offline lane)

Lane: Opus, strictly offline. No `/dev/kfd`, no `gpuq`; `/srv/dev-bulk/vj-ds41-swarm/repo` was not modified.
Work tree: `/tmp/stage3_b2_build` (rsync of the repo without `build-gpu`). hipcc is TheRock 7.12, `--offload-arch=gfx906`.
Pack: `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d` (136 kept experts/layer, 44E DSpark bank).
Overlay: `$MNT/ai-active/models/deepseek/v4.1-flash-1214-mtp-overlay` (128E DSpark, 6,454,399,624 B).

Deliverables in this directory:
- `lane.patch`: applies cleanly (`git apply --check`) to the repo as of 2026-12-19 11:44, which includes the concurrent upstream edits.
- `hsaco/`: the 2 new code objects. Every existing `.hsaco` is byte-identical to a pristine build of the same source.
- `logs/`: every command output cited below.

---

## TL;DR

| Item | Result |
|---|---|
| ikey dtype today | **fp32**, 512 B/row (`idx_dim` 128 x 4 B). The values are already E2M1 x UE8M0(32) by construction (`fp4_row` mode 0). |
| New format (`VJ_DS41_IKEY_MXFP4=1`, opt-in, default off) | Packed **MXFP4**, 68 B/row (64 B nibbles + 4 B UE8M0). **Bit-exact**: decode reproduces the fp32 image bit for bit, so selection is identical (100.000% top-512 overlap). Chosen over FP8 because FP8 (132 B/row) is lossy and saves less. |
| Exact VRAM saved by ikey, ctx=1M, every rank | **1,163,919,360 B = 1.0840 GiB/rank** (ikey 1,342,177,280 -> 178,257,920 B). The arena delta equals the ikey-region delta to the byte; nothing else moves. |
| Exact VRAM saved by DSpark routed experts at Q2 g64 (draft-only, 128E overlay) | **566,227,200 B = 0.5273 GiB/rank** on ranks 0/2, 566,231,040 B on rank 1. Backbone bytes identical. (44E pack bank: 0.1813 GiB/rank.) |
| Total freed, 128E DSpark + 1M ctx | **1,730,146,560 B = 1.6113 GiB/rank = 335 Q3 g64 expert shares (8.38 experts/layer over 40 layers)** |
| Combined budget: 136E backbone + 128E Q2 DSpark + 1M MXFP4 KV + verify M=6 | **30.9733 GiB (ranks 0/2), 30.6645 GiB (rank 1): DOES NOT FIT 30.2** (-791.9 MiB) |
| Extra Q3 g64 experts that fit at <= 30.2 GiB, 128E DSpark, ctx 1M | **0**. The plan must remove **161 expert shares (~4.02/layer, avg <= 131.9 experts/layer)**. |
| Same with 128E DSpark at ctx 64K / 128K / 256K | +40 / +26 / +0 experts (1.01 / 0.67 / 0.00 per layer) |
| Same with the current 44E DSpark bank at 1M | fits at 30.1033 GiB, **+20 experts** (0.50/layer) |

The freed bytes are real and exact, but they do not pay for Recipe E's "136+ experts **and** 128E DSpark **and** 1M ctx" at 30.2 GiB.
Before 128E, these remain open: B2.3 (MTP trunk sharding), B3 refit or g128 on cold layers, or a ctx cap of 256K for the 128E profile.

---

## Task 1: ikey compression

### Audit (current code)
- Allocation: `core/vm_engine.cpp` CSA state `ikey_stride = idx_dim * 4u` (idx tail), and a fixed `512` in `kv_comp_fused`. `kv_record(..., kind=2 /*Ikey*/, row_stride=512)`. At 1M there are 4 ikey regions/rank (ratio-4 CSA layers), totalling 1,342,177,280 B.
- Writer: `vj_ds41_fp4_row` mode 0, `dst=1`. Each 32-element block: amax -> UE8M0 ceil scale -> E2M1 RTN -> **fp32 image of code x scale**. The stored values are therefore exactly representable as MXFP4 (`e2m1_code x 2^(e-127)`), and fp32 stores 4 B for 4.25 bits of information.
- Readers:
  - `vj_ds41_idx_score` (scalar `kTagCsaScore`)
  - `vj_ds41_raw_idx_score_select` (fused raw M=1, `RAW_IDX_FUSE`)
  - verify `vjidx` batched `vj_ds41_idx_score_m` / `_m12` (`VEGAJET_DS41_VERIFY`)
  - fast-prefill `emit_raw_idx_wide`
  - prefill turbo int8 idx (`vj_ds41_idx_score_i8_m`, opt-in)
- The other fp32 writers are the fused index tail and `kv_comp_fused`.

### Design
- **Format.** A row is `D/2` bytes of nibbles (low nibble = even element) followed by `D/32` UE8M0 bytes, so 68 B at D=128. Decode is `e2m1_lut[code] * e8m0(byte)`: one 32-bit immediate LUT (`0xC8643210`), sign from bit 3, no table memory.
- **Alignment.** Rows are dword-aligned only for `D % 128 == 0`. The kernels, packers, lowering and a `static_assert` require that (DS4.1: D = 128). The CPU test proves D=64 is rejected.
- **Separate twins, compile-time specialised.** Every existing kernel stays byte-identical, and the default path is unchanged (verified):

  | Object | Symbols | Replaces (when on) |
  |---|---|---|
  | `vj_ds41_ikey_mx4.hsaco` | `vj_ds41_ikey_mx4_write` (Fp4RowArgs ABI, mode 2), `vj_ds41_idx_score_mx4` (idx_score ABI), `_m` / `_m12` batched variants on `vjidx::Args` | `fp4_row` ikey writer, `idx_score`, verify `fp4_row_fast_m` / `idx_score_m` / `_m12` |
  | `vj_ds41_raw_idx_score_select_mx4.hsaco` | `vj_ds41_raw_idx_score_select_mx4` (same 80 B ABI, flag bit 3 = `kSelIkeyMx4`, set only by the packer) | fused raw M=1 score+select |

- **Lowering** (`core/vm_lower_ds41.cpp`): `VJ_DS41_IKEY_MXFP4=1` (opt-in) does the following.
  - Switches both ikey `fp4_row dst=1` launches to mode 2.
  - Tags every ikey reader (`kTagCsaScore`, `kTagCsaScoreSelect`) with `ikey_fmt=1`. The attr exists only when the flag is on, so default plans are unchanged.
  - Disables the fp32-only fused idx tail and `kv_comp_fused` for those layers.
  - Disables prefill turbo int8 idx.
- **Engine.** Each CSA layer records `ikey_fmt`. Readers must match the writer's format (`bad()` otherwise), mixed writers are rejected, the region `row_stride` is 68, and the verify `vjidx` binder plus the fast-prefill wide path select the `_mx4` symbols.
- **Prefix cache.** `prefix_cache_12g` reads `row_stride` from the region and `Layout::fingerprint` includes it, so old fp32 spill records are rejected rather than misread. As a side effect, host prefix-cache bytes drop from **2000 to 890 B/tok** (bytes@1M: 2,099,879,936 -> 935,960,576 B).

### ISA gates (gfx906, `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --audit`, `vj_hsaco_gate`, `vj_isa_scan`)
| Kernel | VGPR | SGPR | LDS (B) | Scratch | .text (B) | Flat | Audit |
|---|---|---|---|---|---|---|---|
| `vj_ds41_ikey_mx4_write` | 14 | 26 | 0 | 0 | 1,128 | 0 | PASS |
| `vj_ds41_idx_score_mx4` | 20 | 40 | 128 | 0 | 1,404 | 0 | PASS |
| `vj_ds41_ikey_mx4_write_m` / `_m12` | 14 | 30 | 0 | 0 | 1,472 | 0 | PASS |
| `vj_ds41_idx_score_mx4_m` / `_m12` | 20 | 44 | 128 | 0 | 1,600 | 0 | PASS |
| `vj_ds41_raw_idx_score_select_mx4` | **38** | 68 | **4,104** | 0 | **12,792** | 0 | PASS |

All 7 kernels pass every limit (<= 40 VGPR, <= 12 KB LDS, <= 16 KB .text, 0 spills, 0 flat), plus `vj_hsaco_gate` (all classified in `hsaco_gates.txt`), `vj_isa_scan` and the ISA audit (no terminal-drain or hazard flags). Output: `logs/strict_gate_mx4.log`. SHA-256 sums are in `hsaco/SHA256SUMS`.

Pre-existing gate failures, untouched and unchanged by this lane:
- `vj_ds41_hc_boundary_v3`: VGPR 49 > 48.
- `vj_ds41_idx_select_fast(_m)`: 19 KB LDS > 12 KB.
- Baseline fp32 `vj_ds41_raw_idx_score_select`: 17,280 B .text > 16 KB.

The mx4 twin of that last kernel is smaller (12,792 B): it uses one scoring loop and a single `build_mask` call site.

### Parity (`tests/test_ds41_ikey_mx4_cpu.cpp`, CPU, `logs/test_ds41_ikey_mx4_cpu.log`)
- Format: 4007 rows / 512,896 elements, including zeros, denormal scales, +-6 and ties. **0 bit mismatches** between decode(MXFP4) and the fp32 image.
- Device-order emulation: 12,000 rows x {32, 20, 8, 1} heads, in exact lane / butterfly order. Both `idx_score_mx4` and the raw four-head interchange show **0 bit mismatches** vs fp32.
- Selection: 36 cases (n 600..65536; random, realistic (heavy-tailed, correlated), and needle; flags 0/1/3). Scores are bit-identical, with **100.0000% top-512 overlap** in the worst case, and the needle is always selected.
- Raw fused replay: 72 cases (cv 0..20000, flags 0..3, fused fp4 on/off). Selection and mask are identical.
- Lowering: the 40-layer plan with raw-fuse off/on has an identical launch count, 4 mode-2 writers and 8 tagged readers, and no new attrs in the default plan.

### VRAM proof (`tests/test_ds41_40l_vram_fit.cpp`, new `VJ_FIT_IKEY=1` mode)
These are host MockBackend `VmEngine::create` runs: the exact per-rank allocation with no upload and no device. Both legs use promoted defaults, `VEGAJET_DS41_VERIFY=6`, ctx=1,048,576, and differ only in the flag. Values are per rank, in GiB, in a roomy 36 GiB arena.

| Config | Rank | used fp32 ikey | used MXFP4 ikey | saved (B) | headroom to 30.2 (MXFP4) |
|---|---|---|---|---|---|
| no DSpark | 0 / 1 / 2 | 30.2297 / 29.9209 / 30.2296 | **29.1457 / 28.8369 / 29.1456** | 1,163,919,360 each | +1079.6 / +1395.8 / +1079.7 MiB |
| DSpark 44E, full plan | 0 / 1 / 2 | 31.3686 / 31.0598 / 31.3683 | 30.2846 / 29.9758 / 30.2843 | 1,163,919,360 each | -86.6 / +229.6 / -86.3 MiB |

The test checks:
- the arena delta == ikey delta (byte-exact)
- stride 512 -> 68
- row counts equal
- window / cmp / pool regions unchanged
- weights unchanged
- verify rows unchanged
- MXFP4 used <= 30.2

**PASS** for no-DSpark. The DSpark-44E leg exceeds 30.2 without Q2 DSpark (see Task 2).

Bonus, promoted M12 config at 1M in the stock 30.5 GiB arena (`VJ_FIT_M12=1`):

| DSpark | fp32 ikey | MXFP4 ikey |
|---|---|---|
| off | verify auto-capped to **M=2** | full **M=12** (29.41 GiB) |
| on | engine create **fails** (`CSA state ikey: no room`) | creates with **M=7** |

---

## Task 2: 128E DSpark routed experts at Q2 g64 (draft-only) and the combined budget

### Sizes
- Q3 g64 expert matrix (2304 x 5120): 4,423,680 + 737,280 + 16 = **5,160,976 B**. One expert (w1+w2+w3) = **15,482,928 B**.
- Q2 g64 (planar, zero-LUT, no FWHT; `ds41_dspark_q2::q2_experts_image_bytes`): 2,949,120 + 737,280 + 16 = **3,686,416 B**/matrix, i.e. 11,059,248 B/expert. That's -4,423,680 B/expert (-28.57%).
- 128E overlay: 3 MTP layers x 128 experts = 384 experts. Each rank holds 1/3 of every expert (row split; measured `blk.2` 136 experts = 701,897,472 B/rank, i.e. **5,161,011 B per expert per rank** including alignment). Per rank, the MTP routed bank goes from **1,981,827,072 B to 1,415,596,032 B (Q2)**.
- Existing machinery: `VJ_DS41_DSPARK_Q2_EXPERTS=1` (lowering `vm_lower_ds41.cpp:1786`, engine weight format `vm_engine.cpp` Q3->Q2 for `dspark_q2_experts`-tagged mtp layers only; backbone untouched and asserted). No code change was needed for the transcode itself.
- Sizing note: the old vram_fit filter dropped all mtp launches, so the plan-driven Q2 selection was never sized, and ~267 MiB of real DSpark state was hidden. New `VJ_FIT_KEEP_MTP=1` keeps them (MockBackend creates fine).

### Combined budget (`VJ_FIT_B2=1`)
Setup: promoted defaults, verify M=6, full DSpark plan. Values are GiB/rank, worst rank (0) with rank 1 in brackets; the row for the requested configuration is in bold.

**128E overlay (`VEGAJET_MTP_OVERLAY`), ctx = 1M:**

| ikey | DSpark experts | used | headroom to 30.2 |
|---|---|---|---|
| fp32 | Q3 g64 | 32.5847 (32.2758) | -2441.9 MiB |
| MXFP4 | Q3 g64 | 31.5007 (31.1918) | -1331.9 MiB |
| fp32 | Q2 g64 | 32.0573 (31.7485) | -1901.9 MiB |
| **MXFP4** | **Q2 g64** | **30.9733 (30.6645)** | **-791.9 MiB** |

At this point weights are 29.765 GiB/rank on rank 0 (backbone 27.999 + DSpark 1.766), and KV/state/workspace is 1.208 GiB.

**128E overlay, MXFP4 + Q2, by ctx:**

| ctx | worst rank used | room to 30.2 | extra Q3 g64 experts (worst rank) |
|---|---|---|---|
| 64K | 30.0063 | +0.1937 GiB | **+40** (1.01/layer) |
| 128K | 30.0705 | +0.1295 GiB | **+26** (0.67/layer) |
| 256K | 30.1992 | +0.0008 GiB | **0** |
| 512K | 30.4572 | -0.2572 GiB | -54 (-1.34/layer) |
| 1M | 30.9733 | -0.7733 GiB | **-161 (-4.02/layer)** |

**Current 44E pack bank, 1M, MXFP4 + Q2:** 30.1033 GiB (rank 1: 29.7945), +99.0 MiB, so **+20 experts** (0.50/layer).

Checks asserted by `VJ_FIT_B2`:
- Q2 saving == MTP routed-bank delta (within guard/alignment slack: 3,840 B on ranks 0/2)
- delta == ideal 28.57% within 4 KiB/tensor
- backbone routed bytes identical
- weights delta == saving
- final <= 30.2

The last check **fails** for 128E at >= 512K, and that is the honest verdict.

Other lever checked: `VJ_DS41_DSPARK_W4_MTP=1` (main_proj FP8 -> Q4) only saves **36.7 MiB/rank** (1M 128E: 30.9367 GiB).

### Answer
- Freed per rank by B2.1 + B2.2: **1.0840 + 0.5273 = 1.6113 GiB (1,730,146,560 B)**. That equals **335 Q3 g64 expert shares**, about **8.4 experts/layer** over 40 layers.
- At **30.2 GiB, 128E DSpark, ctx=1M, verify M=6**, the B1 starting point (136 experts/layer) is still **0.773 GiB over**. So Recipe E gets **no extra experts**. It must average **<= 131.9 experts/layer** (161 fewer expert shares).
- The alternatives are a ctx cap (<= 256K: 136 experts; 64K: ~137), more freeing (B2.3 trunk sharding, g128 cold layers), or a smaller DSpark bank (44E: +20 experts at 1M).

---

## Caveats / still needed
1. **No GPU run** (by instruction). Needed before promotion:
   - NIAH 32K / 128K / 512K / 1M with `VJ_DS41_IKEY_MXFP4=1`
   - raw M=1 tok/s A/B
   - top-512 agreement on live states

   The format is bit-exact, so the expected NIAH result is identical to fp32. The raw single-WG 1M scan now reads 68 instead of 512 B/row and should get faster, but this is unmeasured.
2. **`VJ_DS41_DSPARK_Q2_EXPERTS` is quarantined on the live `kfd` backend** (`vm_engine.cpp`: refused unless `VJ_ALLOW_QUARANTINED=1`; "known MI50 KFD/BAR0 hazard"). The bytes here are sizing-only. Q2 DSpark needs:
   - the offline fix plus an Astra safety audit
   - the B2.2 energy-matched refit
   - an acceptance-rate measurement

   Q2 only costs acceptance, not correctness, because drafts are target-verified.
3. In the roomy 36 GiB test arena, M=12 verify is not auto-capped, so `VJ_FIT_IKEY` + `VJ_FIT_VERIFY=12` + DSpark reports rank 0/2 at 30.284 GiB. In the production 30.5/30.2 arena the cap kicks in (see the M12 table).
4. **Pre-existing, unchanged:** default `test_ds41_40l_vram_fit` mode (no promoted defaults; weights 30.488 GiB > 30.2 test arena) fails identically on a pristine repo build (`logs/fit_default.log`).
5. The deployed `build-gpu/hsaco` artifacts are stale vs current source for 23 objects. This is pre-existing: a pristine rebuild differs from them identically.
6. **Upstream changed concurrently** during the lane (11:18 and 11:44). The tree was re-synced and `core/vm_engine.cpp` was 3-way merged (`git merge-file`, 0 conflicts). The patch contains only this lane's hunks.
   Later, around 11:55, upstream also edited `core/ds41_defaults.hpp` and `tests/test_ds41_defaults.cpp`. Those files are not in the patch, and it still passes `git apply --check`. That change makes the zero-flag default `VEGAJET_DS41_VERIFY=6` (was 12) and turns `VJ_DS41_DEPTH_GOV` off. Neither changes these measurements, because every fit mode sets `VEGAJET_DS41_VERIFY` explicitly and the depth governor is a runtime-only toggle.

## Files (lane.patch)
NEW:
- `ops/kernels/vj_ds41_ikey_mx4.hip`
- `tests/test_ds41_ikey_mx4_cpu.cpp`

MODIFIED:
- `ops/kernels/vj_ds41_csa_common.hpp`: MXFP4 helpers. Codegen of existing objects is unchanged.
- `ops/kernels/vj_ds41_csa.hip`: CPU emu mode 2 + `vj_ds41_cpu_idx_score_mx4`. Device code unchanged.
- `ops/kernels/vj_ds41_raw_idx_score_select.{hip,hpp}`: `VJ_RAW_IDX_IKEY_MX4` twin.
- `ops/kernels/vj_ds41_verify_idx.hpp`
- `ops/kernels/hsaco_gates.txt`
- `cmake/hsaco_manifest.cmake`
- `cmake/lanes/ds41_bringup.cmake`
- `core/vm_lower_ds41.{hpp,cpp}`
- `core/vm_ds41_dispatch.{hpp,cpp}`
- `core/vm_engine.cpp`
- `core/ds41_verify_idx.hpp`
- `core/ds41_dispatch_hot.cpp`
- `core/ds41_prefill_trunk.hpp`
- `tests/test_ds41_40l_vram_fit.cpp`: `VJ_FIT_IKEY`, `VJ_FIT_B2`, `VJ_FIT_KEEP_MTP`.

## Regression evidence
These runs used the final merged tree (= repo working tree + `lane.patch`); outputs are in `logs/` (`summary.txt`, `build*.log`, per-test logs).

| Check | Result |
|---|---|
| `test_ds41_ikey_mx4_cpu` (new) | PASS |
| `test_ds41_csa_dispatch` | PASS (13 dispatches) |
| `test_w72_verify_wins_cpu` | PASS |
| `test_prefix_cache_12g` | OK |
| `test_ds41_defaults` / `test_ds41_prefill_safety` | PASS / PASS |
| `test_spec_cascade` / `test_spec_replay` | 2693/2693 / PASS |
| `VJ_FIT_IKEY` no-DSpark, 1M, M=6 | PASS (byte-exact saving) |
| `VJ_FIT_B2` 44E bank 1M; 128E at 64K / 128K / 256K | PASS (fit) |
| `VJ_FIT_B2` 128E at 512K / 1M (also +W4_MTP) | FAIL: does **not** fit 30.2 (this is the verdict, not a bug) |
| `VJ_FIT_M12` 1M promoted, fp32 ikey (default path) | **byte-identical used bytes vs the pristine repo build** (32,269,077,760 / 32,266,940,416 / 32,268,983,040 B) |
| Default `test_ds41_40l_vram_fit` | FAIL, identical numbers on the pristine build (pre-existing) |
| `test_ds41_engine_bind` | refuses 88 GiB packs by design (needs a <=12 GiB pack); not applicable |
| Existing `.hsaco` | byte-identical to a pristine build of the same source |

`ninja -k 0` hsaco failures are all pre-existing or upstream-in-progress and independent of this lane (none include `vj_ds41_csa_common.hpp`, `raw_idx_score_select`, `verify_idx` or the mx4 sources):
- `vj_ds41_raw_mega_recv`: compile error `undeclared identifier 'vjraw'`. This breaks `raw_mega` and `raw_ar_hc_recv`.
- `vj_ds41_hc_boundary_v3`: VGPR 49.
- `vj_ds41_hc_attn_boundary_fused`: VGPR 43.
- `vj_ds41_k7_down_compute` (k7_compute_bench): VGPR 43.
- `vj_ds41_sol_mega`: VGPR 43.
- `vj_dspark_*_v3_batch` (sol_dual_bf16): audit flags.

`lane.patch` is a diff against the repo **working tree** (the repo has uncommitted upstream work; HEAD `df41fc7`). It covers 20 files, 1,719 lines. `git apply --check` + apply on an rsync copy reproduces the lane tree exactly.
