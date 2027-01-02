# W71 — gfx906 prefill HSACO audit (DS4.1 `VJ_DS41_FAST_PREFILL=1`)

Offline only: CPU, compilers and Python. No `/dev/kfd`, no `gpuq`; the repo was only read (`git status` clean).
Everything is staged in `/srv/dev-bulk/vj-ds41-swarm/w71_sonnet_prefill_kernels/`.

**Evidence labels.** `[tool]` means read directly from the HSACO ELF notes, the strict gate or the disassembly.
`[static]` means derived from instruction counts. `[model]` means a roofline built on stated assumptions.
**No number in this report is a hardware measurement.** `[static]` ceilings are upper bounds; real runs sit lower.
All `[model]` rows rest on the "Model assumptions" list in section 4, which is where to check them.

---

## 0. Bottom line

1. **All four HSACOs pass `vj_strict_gate.py --max-vgpr 64`.** There are zero spills, zero flat ops, zero `s_bfe_i64` and wave64 everywhere.
   Nothing is *illegal*; the limits are structural.
2. **The MoE is the first wall, and it is a chunk-size wall, not an ALU wall.** `[model]`
   - DS4.1 fast prefill caps each chunk at **M ≤ 128**: the kernels `refuse()` any larger M, and the host CSR builder / shape checks in `vj_moe_q3_grouped_abi.hpp` reject it too.
   - With 384 experts and top-6, a 128-token chunk touches about 332 experts at about 2.3 tokens each.
   - Each chunk therefore re-streams almost every expert's weights from HBM.
   - The HBM floor is about **1.4k tok/s** at M=128 for MoE weights alone, assuming 800 GB/s per card, 42 layers and a 3-way split.
   - The range is 1.24k to 1.59k tok/s over 700 to 900 GB/s. See section 4.
   - No dp4a optimisation can pass that floor. M=256 raises the floor to 2.5k tok/s and M=512 to 4.9k.
3. **Under that wall the MoE kernels are ALU-inefficient.**
   - `v_dot4` is only **10–30 % of the VALU cycles** in the gate+up and down hot loops (all-path static count).
   - The tile-sized work is dominated by per-block fixed cost:
     - a branchy software `h2f()` that runs twice per 32-weight block;
     - quarter-rate `v_mul_lo_u32` address math, 16 per iteration in gu8;
     - one redundant dependent token-index load per selection per iteration.
   - Two **source-level candidates** fix this. They are staged as HSACOs (section 6) and cut hot-loop VALU cycles by 19–28 % `[static]`.
   - **They are NOT hardware-validated.** See section 6 for the status and the validation procedure.
4. **The Q8 dense GEMM is the best-written kernel** and has a roof ceiling of 53–68 % of dp4a `[static]`, but its K-loop is not software-pipelined.
   - Load → `vmcnt(0)` → LDS write → barrier → compute runs with a load-use distance of 0 inside each workgroup.
   - It leans entirely on 4 waves/SIMD from other workgroups to hide latency.
5. **Flash-MLA prefill is VALU-decode-bound.** The E2M1 compressed-row decode costs about 160 VALU instructions per row per wave, of which 18 are FMAs.
   - Every head's wave re-decodes identical rows: the selected-row list is per query, not per head, yet the grid is `(tiles, heads)`.
   - The fp32-equivalent ceiling is about 1.3 TFLOPS against a 13.4 TFLOPS peak `[static]`.
6. **`vj_prefill_w4a8` is not in the DS4.1 fast-prefill suite.** It is the `VEGAJET_PREFILL_W4A8` lever, loaded from `core/kfd_runtime.cpp`.
   - The suite's symbol list is `vj_prefill_gemm_q8_*`, `vj_mla_flash_prefill` and `vj_prefill_moe_q3_*`.
   - It is audited here as requested, but it cannot explain a DS4.1 prefill number.

---

## 1. Strict gate (`--max-vgpr 64 --gate-bin-dir build-gpu`) `[tool]`

Raw output is in `gate/*.gate.txt`. All rc=0.

| HSACO | kernel | VGPR | SGPR | LDS B | SCR | text B | FLAT | MUL32 | BFE64 | gate verdict |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| vj_prefill_w4a8 | `vj_prefill_w4a8_64x128_kernel` | 63 | 41 | 32256 | 0 | 3064 | 0 | 5 | 0 | PASS |
| vj_prefill_moe_q3_grouped | `…_prep` | 12 | 24 | 0 | 0 | 896 | 0 | 4 | 0 | PASS |
| | `…_gu4` | 48 | 90 | 2048 | 0 | 4792 | 0 | 12 | 0 | PASS |
| | `…_gu8` | 59 | 98 | 2048 | 0 | 6524 | 0 | 20 | 0 | PASS |
| | `…_dn4` | 44 | 71 | 0 | 0 | 2568 | 0 | 2 | 0 | PASS |
| | `…_dn8` | 52 | 91 | 0 | 0 | 3592 | 0 | 2 | 0 | PASS |
| | `…_dns4` | 46 | 63 | 0 | 0 | 2644 | 0 | 7 | 0 | PASS |
| | `…_dns8` | 51 | 86 | 0 | 0 | 3620 | 0 | 10 | 0 | PASS |
| | `…_combine` | 8 | 31 | 0 | 0 | 556 | 0 | 4 | 0 | PASS |
| vj_mla_flash_prefill | `vj_mla_flash_prefill` | 43 | 46 | 8192 | 0 | 6484 | 0 | 3 | 0 | PASS |
| vj_prefill_gemm_q8 | `…_32x64_kernel` | 63 | 44 | 7296 | 0 | 5460 | 0 | 7 | 0 | PASS |
| | `…_64x64_kernel` | 59 | 42 | 9728 | 0 | 5536 | 0 | 8 | 0 | PASS |
| | `…_32x64_h16_kernel` | 63 | 45 | 7552 | 0 | 5912 | 0 | 7 | 0 | PASS |
| | `…_64x64_h16_kernel` | 60 | 44 | 10240 | 0 | 6056 | 0 | 9 | 0 | PASS |

The gate's label "PASS(5-wave >40)" is coarse. At 56–63 VGPRs the real VGPR-limited occupancy is **4 waves/SIMD**, not 5 (section 2).

`--audit` (`audit/*.audit.txt`) flags every kernel for `TERMINAL_DRAIN` and low x4-per-wait.
- **`TERMINAL_DRAIN`** is one outstanding store at `s_endpgm`. That is the final result store, so it is benign.
- **x4/wait** is a dwordx4-per-`vmcnt` ratio. It is **0.25 to 0.57** for the Q8 GEMM, gu4/gu8, MLA and W4A8 (below the gate's 2.5 target), and 1.1 to 1.45 for dn/dns.
  Loads are consumed almost immediately after issue.
- **Load-use distance** is 2 instructions in gu4/gu8 and **0** in the Q8 GEMM K-loop.

## 2. Occupancy `[tool]` + gfx906 rules

Rules used: 256 VGPR per lane per SIMD with granule 4, 64 KiB LDS per CU, 4 SIMDs per CU. Source: `scripts/tables.py`, output in `gate/occupancy_table.md`.

| kernel | VGPR | LDS B | WG thr | WG/CU (VGPR / LDS) | **resident waves/SIMD** | limiter |
|---|--:|--:|--:|--:|--:|---|
| gemm_q8 32x64 | 63 | 7296 | 128 | 8 / 8 | **4** | VGPR (no headroom: 63 → cap 64) |
| gemm_q8 64x64 | 59 | 9728 | 256 | 4 / 6 | **4** | VGPR |
| gemm_q8 32x64_h16 | 63 | 7552 | 128 | 8 / 8 | **4** | VGPR |
| gemm_q8 64x64_h16 | 60 | 10240 | 256 | 4 / 6 | **4** | VGPR |
| moe prep | 12 | 0 | 128 | 20 / – | 10 | – |
| moe gu4 | 48 | 2048 | 256 | 5 / 32 | 5 (launch_bounds says 4) | VGPR |
| moe gu8 | 59 | 2048 | 256 | 4 / 32 | **4** | VGPR **and SGPR 98/102** |
| moe dn4 / dns4 | 44 / 46 | 0 | 256 | 5 / – | 5 | VGPR |
| moe dn8 / dns8 | 52 / 51 | 0 | 256 | 4 / – | **4** | VGPR |
| moe combine | 8 | 0 | 256 | 10 / – | 10 | – |
| mla_flash_prefill | 43 | 8192 | 512 | 2 / 8 | **4** | WG quantisation |
| w4a8 64x128 | 63 | 32256 | 512 | 2 / 2 | **4** | VGPR **and** LDS (both exactly bind) |

Notes:
- **MLA flash** needs only 43 VGPRs (5 waves/SIMD would fit), but a 512-thread workgroup is 8 waves, so only 2 WGs fit per CU.
  That is 4 waves/SIMD, and one wave per SIMD of VGPR headroom is wasted.
- **gu8 is pinned by SGPRs, not VGPRs.** At 98 of about 102 usable SGPRs, any extra loop-invariant scalar spills. See finding F3.
- **W4A8** has 63 VGPRs and 32,256 B of LDS. Both limits land on exactly 2 WGs, so it has no slack in either dimension.

## 3. ISA hot-loop metrics

Sources: `isa/*.s` (llvm-objdump), `isa/hot.json`, `cand/loopcmp.json`.
- **Peak INT8:** 60 CU × 4 SIMD × 16 lanes × 8 ops × 1.746 GHz = **53.6 TOPS**. This matches the repo's own comment.
- **Ceiling used:** `v_dot4 / total VALU` in the hot loop × 53.6 TOPS.
- **LDS util** = (ds_read × 2 clk × 4 SIMD) / (VALU × 4 clk), the share of the LDS pipe if all 4 SIMDs run the loop in lockstep.

### 3a. GEMM kernels, per K-tile (BK = 64), one wave `[static]`

| kernel | dot4 | total VALU | ds_read | s_waitcnt | barriers | dot4 / VALU | **INT8 ceiling** | LDS util |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| q8 32x64 | 256 | 389 | 104 | 95 | 2 | 65.8 % | **35.3 TOPS** | 54 % |
| q8 64x64 | 256 | 377 | 136 | 93 | 2 | 67.9 % | **36.4 TOPS** | 72 % |
| q8 32x64_h16 | 256 | 483 | 112 | 100 | 2 | 53.0 % | **28.4 TOPS** | 46 % |
| q8 64x64_h16 | 256 | 475 | 144 | 99 | 2 | 53.9 % | **28.9 TOPS** | 61 % |
| w4a8 64x128 (per K-tile = 2 blocks) | 256 | 490 | 152 | 84 | 1 | 52.2 % | **28.0 TOPS** | 62 % |

These are issue-slot ceilings. Real throughput is lower because of the stalls in F1 and F2.

### 3b. MoE hot loop (one b-iteration, T = MAXT, all code paths counted) `[static]`

This is the b-loop of `gu_impl`/`dn_impl`. VALU cycles are 4 per op and 16 per quarter-rate op (`v_mul_lo_u32`, `v_mad_u64_u32`, `v_exp`, `v_rcp`). **Baseline** is the shipped HSACO.

| kernel | instr | VALU | dot4 | quarter-rate ops | vmem ld | VALU cycles | dot4 share of VALU cycles |
|---|--:|--:|--:|--:|--:|--:|--:|
| gu4 | 426 | 266 | 32 | 16 | 24 | 1256 | **10.2 %** |
| gu8 | 586 | 346 | 64 | 24 | 44 | 1672 | **15.3 %** |
| dn4 | 242 | 144 | 32 | 0 | 15 | 576 | 22.2 % |
| dn8 | 350 | 212 | 64 | 0 | 27 | 848 | 30.2 % |
| dns4 | 253 | 173 | 32 | 8 | 14 | 788 | 16.2 % |
| dns8 | 348 | 233 | 64 | 8 | 26 | 1028 | 24.9 % |

At 53.6 TOPS peak this gives an all-path ALU ceiling of **5.5–8.2 TOPS per card for gu** and **8.7–16.2 TOPS for dn/dns**, versus the dp4a roof.

Counting all paths over-states the baseline cost somewhat, because only one of the Q3 / W4 / denormal-half branches runs per block.

### 3c. Flash-MLA, per selected row per query-wave `[static]`

| phase | instr | VALU | FMA | quarter-rate | VALU cycles | useful FLOP | FLOP/cycle/SIMD | fp32-equivalent ceiling (13.4 TFLOPS peak) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| W (window row via LDS) | 86 | 56 | 18 | 2 | 248 | 2048 | 8.3 | **3.5 TFLOPS (26 %)** |
| C (compressed E2M1 row) | 222 | 161 | 18 | 3 | 680 | 2048 | 3.0 | **1.26 TFLOPS (9.4 %)** |

## 4. Model assumptions and the MoE weight-streaming roofline `[model]`

Script `scripts/roofline.py`, output `verify/roofline.txt`.

Assumptions, taken from repo test configs and not verified against a real checkpoint:
- hidden 5120, MoE inter 2304, 384 routed experts, top-6, one shared expert of the same dims.
- Routed experts are Q3_DOT8 at 0.4375 B/weight; the shared expert is W4_DOT8 at 0.5625 B/weight.
- 42 layers, with the weight stream split evenly over 3 cards.
- 800 GB/s effective HBM per card (about 78 % of 1024).

| M (chunk) | experts touched | tokens/expert | routed GB/layer | HBM-floor ms/chunk/card | **tok/s ceiling (HBM only)** |
|--:|--:|--:|--:|--:|--:|
| 32 | 151 | 1.3 | 2.3 | 41 | 774 |
| 64 | 243 | 1.6 | 3.8 | 66 | 967 |
| **128 (current cap)** | **332** | **2.3** | **5.1** | **90** | **1,417** |
| 256 | 377 | 4.1 | 5.8 | 103 | 2,498 |
| 512 | 384 | 8.0 | 5.9 | 104 | 4,906 |
| 1024 | 384 | 16.0 | 6.0 | 104 | 9,809 |

Sensitivity at M=128: L=40 gives 1,488 tok/s; 900 GB/s gives 1,594; 700 GB/s gives 1,240.

- **`moe_pick_tile` selects T = 4 at M=128** (mean fill 2.3 < 6), so **`gu4`/`dn4` is the kernel that actually runs**, not gu8.
  The T=16 tile in the host enum has no exported kernel.
- **Flash-MLA wall.** If all 42 layers carry 512 selected rows and the 64 heads split evenly over 3 cards, the section 3c cycles give about **2.5 ms per layer-chunk**.
  That is about 104 ms per 128-token chunk, or about 1.2k tok/s from attention alone, roughly the same size as the MoE floor.
  The estimate scales linearly with the fraction of layers that have a 512-row index list, so treat it as an upper bound.

Together these put the two heaviest phases of a 128-token chunk at roughly 90 ms (MoE) plus up to about 100 ms (MLA), before dense GEMMs, AllReduce and hyper-connection work. That puts prefill well below 1,500 tok/s, consistent with the observation behind this audit.

## 5. Bottlenecks, ranked

**F1. MoE chunk cap M ≤ 128 (HBM floor).** `[model]`
- This is the dominant limit. See section 4.
- The cap is enforced in at least five places: `prep`, `gu`, `dn` and `combine` each refuse `M > 128`, and the host `build_csr` and shape checks in `vj_moe_q3_grouped_abi.hpp` return false for it.
- **Fix:** accept M up to 512 (tile ≥ 8) and add the missing T = 16 kernel. A bigger chunk also makes ALU efficiency (F2) matter, so fix F2 together with it.
- This is a design and host change, not a drop-in HSACO. It needs a GPU.

**F2. MoE per-block fixed cost, with `dot4` at 10–15 % of VALU cycles in gu.** `[static]`
Three separable causes, all visible in `isa/vj_prefill_moe_q3_grouped.s`:
- **a. Software `h2f()` (half → float) compiled into divergent exec-mask branches.**
  - It is called for `wscale` and `wzero` on every block in gu, dn and dns, plus a data-dependent denormal-normalise loop.
  - **Fix:** `v_cvt_f32_f16` (`__half2float`). It is bit-identical for all non-NaN halves. This is candidate **B** in section 6.
- **b. Per-selection token index reloaded each iteration, with quarter-rate address math.**
  - In `gu_impl`, `rtok.u32(sel0+t)` is a global load that sits inside the b-loop for every selection `t`.
  - It feeds `mv*dim` and `mv*nblocks`, which are two `v_mul_lo_u32` at 16 cycles each.
  - That costs 8 extra dependent vmem loads and 16 `v_mul_lo_u32` per b-iteration in gu8.
  - **Fix:** stage the per-selection bases in LDS once per tile. This is candidate **A**.
- **c. `v_mad_u64_u32` in the W4 sign-extend** (`expand_int4x8`), eight per 32-weight block.
  - This is the shared-expert path only. It is quarter-rate.
  - **Fix (not implemented):** use offset-binary nibbles (`w & 0x0F0F0F0F`) and subtract `8·xsum`. That is exact in int32.
  - It needs a nibble-interleaved activation plane layout from `prep`, so it is not a one-file drop-in.

**F3. SGPR wall on gu8/dn8.**
- gu8 is at 98 of about 102 SGPRs, and dn8 is at 91.
- Rebuilding without `-mllvm -disable-machine-licm` makes gu8 **fail the gate with 13 SGPR spills** (63 VGPR / 100 SGPR). So that flag is load-bearing.
- Do not remove it. Hoist invariants through LDS instead (candidate A does exactly that).
- The W4A8 object is built **without** the flag; I rebuilt it without the flag and it reproduces the shipped HSACO bit-identically.

**F4. Q8 dense GEMM K-loop is not software-pipelined.**
- Loop order is `buffer_load → s_waitcnt vmcnt(0) → ds_write → s_waitcnt lgkmcnt(0) → s_barrier → 16 × (8 ds_read → dot4 groups)`.
- Load-use distance is 0, so the K-tile's global latency is exposed inside every WG.
- The kernel relies on 4 WGs per CU to cover it.
- Inside the compute loop, `ds_read` issues in groups of 8, so LDS latency is only partially hidden.
- Register-staged double buffering, as `vj_prefill_w4a8` does, would help. But the 32x64 kernels sit at 63 VGPRs and the 64x64 at 59, so staging costs about 8 VGPRs and drops to 3 waves/SIMD.
- This is a redesign that must be measured, not a drop-in.
- LDS-pipe load is 54–72 % at the dp4a issue rate (section 3a). A 4x4 micro-tile is already at the practical LDS limit, so there is no easy register-tile win at 4 waves.

**F5. Flash-MLA is VALU-decode-bound and redundant across heads.** `[static]`
- **Redundancy.**
  - Compressed rows are indexed by query only (`list_off = m * n_cmp * 4`, no `h`).
  - The grid is `(tiles, heads)`, so each of the 64 heads decodes the same E2M1 row.
  - Phase C executes 161 VALU instructions per row per wave, of which only 18 are FMAs; the E2M1 decode is most of the remainder, alongside the wave reduction and softmax update.
  - **Fix:** a `(query × 8 heads)` workgroup that decodes each row once into LDS. That is up to about 3× on phase C, but it changes the grid ABI.
- **Barrier cadence.**
  - Phase W stages 4 rows per chunk with 2 `__syncthreads` per chunk.
  - Within each row the ISA chains three dependent loads: span id → row byte → scale. That is 3 serial waits.
  - Raising `kPreWinChunk` to 16 (32 KiB LDS, which fills the CU at 2 WGs) would cut barriers 4×. That constant lives in the shared ABI header.
- **Quantisation.** 43 VGPR / 8 waves means only 4 waves/SIMD, with one wave of VGPR headroom unused.

**F6. W4A8 kernel.**
- It is the best-pipelined of the four: double-buffered LDS, one barrier per K-tile, `sdot4` hot loop 16 dot4 : 8 ds_read.
- It is LDS-pipe and VGPR/LDS-occupancy limited at 2 WGs.
- It is also not part of the DS4.1 path.

## 6. Optimised HSACO candidates (MoE only): UNVALIDATED

Only the MoE object had changes that are both large in the ISA and checkable offline.
**No GPU was touched, so neither candidate has a parity or performance run.** They are static wins only.

Files:

| File | Change | Gate |
|---|---|---|
| `candidates/vj_prefill_moe_q3_grouped.B_h2f_hw.hsaco` | **B** only: `h2f()` becomes `v_cvt_f32_f16` | full gate PASS incl. manifest |
| `candidates/vj_prefill_moe_q3_grouped.AB_lds_h2f.hsaco` | **A + B**: B plus LDS-staged `mv*dim` / `mv*nblocks*4` | full gate PASS incl. manifest |
| `patches/B_h2f_hw.patch`, `A_lds_only.patch`, `AB_lds_h2f.patch` | unified diffs against the shipped `.hip` | – |
| `candidates/SHA256SUMS` | checksums | – |

Gate and ISA results (`build/cand2`, `build/cand3`; the kernarg/ABI metadata of `cand3` diffs identical to the shipped object, `verify/meta_*.txt`):

| kernel | VGPR/SGPR base | **B** VGPR/SGPR | **A+B** VGPR/SGPR | text B base → A+B |
|---|---|---|---|---|
| gu4 | 48/90 | 48/89 | 48/93 | 4792 → 4292 |
| gu8 | 59/98 | 60/97 | **55**/98 | 6524 → 5944 |
| dn4 | 44/71 | 43/66 | 43/66 | 2568 → 2184 |
| dn8 | 52/91 | 51/86 | 51/86 | 3592 → 3208 |
| dns4 | 46/63 | 44/61 | 44/61 | 2644 → 2464 |
| dns8 | 51/86 | 49/84 | 49/84 | 3620 → 3472 |

Whole object: **26,412 B → 23,852 B**. LDS rises 2048 → 2112 B in gu only. Every kernel has 0 spills and no occupancy regression.

Hot-loop effect, all-path VALU cycles per b-iteration, from `cand/loopcmp.json`:

| kernel | base | **B** | **A+B** | change (A+B) |
|---|--:|--:|--:|--:|
| gu4 | 1256 | 1008 | 904 | **−28 %** |
| gu8 | 1672 | 1424 | 1208 | **−28 %** |
| dn4 | 576 | 412 | 412 | **−28 %** |
| dn8 | 848 | 684 | 684 | **−19 %** |
| dns4 | 788 | 708 | 708 | −10 % |
| dns8 | 1028 | 948 | 948 | −8 % |

A+B also removes the 8 per-iteration `rtok` loads (gu8: 44 → 36 vmem loads), and `v_mul_lo_u32` in gu8 falls from 20 to 7.

**Why I believe they are correct (but have not run them):**
- **B** is exact. I extracted the shipped `h2f()` and compared it against IEEE binary16→binary32 for every one of the 65,536 patterns (`verify/h2f_check.cpp`).
  There are 0 mismatches over the 63,490 non-NaN patterns.
  Scales are never NaN in valid weights. Hardware denormal handling is the one thing this check cannot prove; `vj_prefill_w4a8` and the Q8 GEMM already rely on the same instruction.
- **A** is algebraically identical integer math: `s_xab[t] + b*32 == mv*dim + b*32` and `s_xsb[t] + b*4 == (mv*nblocks + b)*4`, both mod 2³².
  - The new `__syncthreads()` sits on uniform control flow. The end-of-row-group barrier already protects the next tile's overwrite of `s_xab`/`s_xsb`.
  - Because the integer dots, scale products and accumulation order are unchanged, outputs should be **bit-identical** to the shipped object. This is not proven here.

**Why these are not claimed as measured wins:**
- At M=128 the shipped tile is T=4, mean fill 2.3. The gu loop is then near the ALU/HBM knee, so an ALU cut of 20–28 % buys only some of itself until F1 (bigger M) is fixed.
- The "−28 %" figures count every code path in the shipped binary, including rare ones (denormal half, W4 and Q3 both counted), so they over-state the runtime saving. A realistic gain is lower.

**Required before adoption (needs a GPU owner):**
1. Run the MoE parity harness on a fixed CSR and compare `eaq`/`eas`/`easum` and `ed`/`out` **bit-for-bit** against the shipped HSACO, for tile 4 and tile 8 and for routed and shared buckets.
2. Time `gu4`/`gu8`/`dn4`/`dn8`/`dns*` against baseline at M = 32, 64 and 128.
3. Only then copy the chosen file to `build-gpu/hsaco/vj_prefill_moe_q3_grouped.hsaco`. I did not do that and did not touch the repo.

I did **not** ship optimised builds of the Q8 GEMM, the MLA kernel or W4A8. I found no change there that is clearly beneficial without a device run (F4/F5 are redesigns).

## 7. Reproduction

All commands are read-only against the repo.

- **Gate:** `python3 -I $REPO/tools/vj_strict_gate.py --max-vgpr 64 --gate-bin-dir $REPO/build-gpu $REPO/build-gpu/hsaco/<name>.hsaco`
  Add `--audit` for the load-use report.
- **Disassembly:** `llvm-objdump -d --mcpu=gfx906 <hsaco>` → `isa/*.s`. ELF notes come from `llvm-readelf --notes`.
- **Analysis:** `scripts/isa_analyze.py` (loop and instruction histograms), `scripts/hot.py`, `scripts/tables.py`, `scripts/loopcmp.py`, `scripts/roofline.py`.
- **Rebuild:** `scripts/build.sh <outdir> <src.hip> [flags]` mirrors the repo's `build.ninja` command (hipcc 7.12 `--genco -O3 -fuse-cuid=none`).
  - Three of the four baselines rebuild **bit-identical** to the shipped HSACO with `-mllvm -disable-machine-licm`: gemm_q8, moe_q3_grouped and mla_flash.
  - `vj_prefill_w4a8` is built without that flag and also reproduces bit-identically.

Directory map: `gate/`, `audit/`, `isa/`, `isa_licm/`, `isa_cand{1,2,3}/`, `build/{base,licm,cand1..3}`, `cand/`, `candidates/`, `patches/`, `verify/`, `scripts/`.
