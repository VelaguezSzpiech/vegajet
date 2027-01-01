# w12 — Sub-wave lane packing for small `K/TP` (`VJ_Q3_DOT8`, `W4A4_dot8`, FP8)

Checklist Item #8 of `w8-xray-extrapolation`, DS41-1214 (Recipe B, TP=3), target `-400 to -1,000 us/tok`.
Offline work only: `hipcc --offload-arch=gfx906` compile, ELF/ISA audit, CPU parity. Nothing was run on
a GPU, no live tree was touched, `/dev/kfd`, `gpuq` and `rocm-smi` were never opened.

Everything below is reproduced by `./run_all.sh` (build log: `build/audit.txt`, `build/parity.txt`).

---

## 1. The geometry, and why the row needs fewer lanes

A routed-`w2` row on one GPU is `K = 2304/3 = 768` columns at 3.5 bits/weight, i.e. **336 B**. The
production GEMV (`ops/kernels/vj_sub4_dot8_gemv.hip`, and the `dot8` body in
`vj_moe_dot8.hiph`) gives a whole row to a whole wave64:

```cpp
for (uint32_t b = lane; b < nb; b += 64u)   // nb = 24 blocks at K = 768
```

so 40 of 64 lanes are idle in every load and the row is one partially filled instruction. Item #8's
fix is to give a row `LANES` lanes and put `64/LANES` rows in one wave. Measured accounting
(`test_subwave_cpu`, section `T0a`), lanes per row 64 → 4, "16 B-unit model" / format-native:

| role | K | fmt | row | 16 B units | L64 | L32 | L16 | L8 | L4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| routed `w2` | 768 | `VJ_Q3_DOT8` 3.5 b/w | 336 B | 21 | **32.8 / 37.5%** | 65.6 / 75.0% | 65.6 / 75.0% | **87.5 / 100.0%** | 87.5 / 100.0% |
| shared `w2` | 768 | `W4A4_dot8` 4.5 b/w | 432 B | 27 | **42.1 / 37.5%** | 84.3 / 75.0% | 84.3 / 75.0% | 84.3 / 100.0% | **96.4 / 100.0%** |
| `wq_b` | 1280 | E4M3 8 b/w | 1280 B | 80 | **62.5 / 62.5%** | 83.3 / 83.3% | **100.0 / 100.0%** | 100.0 / 100.0% | 100.0 / 100.0% |
| `wq_b` alt | 1280 | `W4A4_dot8` | 720 B | 45 | 70.3 / 62.5% | 70.3 / 62.5% | 93.7 / 83.3% | **93.7 / 100.0%** | 93.7 / 100.0% |
| reference | 1280 | `VJ_Q3_DOT8` | 560 B | 35 | 54.6 / 62.5% | 54.6 / 62.5% | 72.9 / 83.3% | 87.5 / 100.0% | 97.2 / 100.0% |

These reproduce Item #8 exactly: 33% → 88% (routed `w2`, 8 lanes), 42% → 96% (shared `w2`, 4 lanes),
62% → 100% (`wq_b` FP8, 16 lanes), 94% (`wq_b` as W4, 8 lanes).

**One finding that changes the arithmetic.** At 3.5 b/w a 32-weight block is 12 B, so a row is a
12 B-stride stream and **16 B alignment is impossible** — the item's "21 `dwordx4`" is an
idealisation of the byte budget, not a loadable shape. The kernel therefore loads one 32-weight
block with `global_load_dwordx3` (12 B, 4 B-aligned, verified in the ISA) and reaches **100%**
of lanes on the code plane at 8 or 4 lanes instead of the idealised 88%. The 16 B-unit column above
is kept so the numbers can still be compared against the checklist.

---

## 2. What was built

| file | role |
|---|---|
| `vj_subwave_dot8_common.hpp` | host **and** device: row geometry, Q3 stripe decode, `v_dot4/v_dot8` wrappers, `h2f`, E4M3 decode, the whole per-lane kernel body (`lane_partial`) and the reduction order. The hipcc kernels and the CPU test instantiate this same source. |
| `vj_subwave_dot8_k768.hip` | `gfx906` kernels: `vj_subwave_{q3,w4}_k768_l{4,8,16}_gemv`, `vj_subwave_f8_k1280_l{4,8,16}_gemv`, `vj_subwave_{q3,w4}_k1280_l{8,16}_gemv`, plus the Q3 activation repack. |
| `test_subwave_cpu.cpp` | CPU parity: decoder exactness, stripe-decode exactness, `v_dot` exactness, end-to-end row parity vs a scalar FP32 reference for every instantiated (format, K, LANES). |
| `audit/extract_hsaco.py`, `audit/audit_hsaco.py` | pull the gfx906 code object out of the host object and gate it (scratch/spills/VGPR/LDS/`.text`/`lds_dword`/`s_bfe_i64`/`buffer_wbinvl1`). |
| `run_all.sh` | one command, all of the above. |

For reference the *baseline* was compiled offline too, straight from the read-only tree
(`build/baseline/base.hsaco` from `w2-pack-prep/src/ops/kernels/vj_sub4_dot8_gemv.hip`, the
production 64-lane form): 21 VGPR, 1,124 B `.text`, `lds_dword = 0`, 6 `ds_bpermute_b32` reduce steps.
It is used for the A/B of load shapes in §6 and is never modified.

### Kernel structure

* **Unit ownership.** Lane `sl` of an `LANES`-lane sub-wave owns work units `sl, sl+LANES, sl+2·LANES, …`
  (unit-stride interleave), so every load instruction of a sub-wave stays inside one 128 B line while
  the wave carries `64/LANES` independent rows. A work unit is a 32-weight block (Q3/W4) or a 16 B quad (FP8).
* **Depth-2 software pipeline.** `#pragma unroll 1` around the round loop, with the next unit's weight
  load issued before the current unit is decoded. Unrolling the loop instead lets the scheduler hoist
  all `R` rounds — for routed `w2` at 4 lanes that is 6·(3 + 8) registers and it spilled 43 VGPRs into
  136 B of scratch. The pipelined form holds **44 VGPR worst case over the whole file, 0 spills**.
* **No LDS.** A single-token GEMV has one activation vector for every row, so it is read straight from
  global with *cached* loads (it stays L1-resident: it is 768 B / 1,280 B) while the 1-hit weight stream
  is `glc=1 slc=1`. Result: 0 B group segment, no `s_barrier`, `lds_dword = 0`. The only `ds_` opcode in
  the object is `ds_swizzle_b32` (13 of them) used for the butterfly reduce.
* **No `v_perm_b32`, no codebook.** The Q3 3-bit code is expanded with masks and shifts (8 stripe words:
  `p = w0 & 0x33333333`, `q = (w0>>2) & 0x33333333`, `r`, `s` from `w1`, plus the `w2` bit-2 stripe
  `p |= (w2<<2) & 0x44444444` etc.). The byte reordering that the engine's `dot16_q8` does with
  8 `v_perm_b32` per 16 codes is moved **out** of the inner loop into `vj_subwave_q3_act_repack`, which
  permutes the activation vector once per token (K bytes, ~0.6 % of the weight bytes of one layer).
* **Epilogue.** Q3 keeps the fractional-zero affine of the engine's CPU reference `gemv_vj_sub4`:
  `scale_w · x_scale · (dot − zero · Σ int8)`, with `Σ int8` the raw ggml `Q8_1` block sum.

---

## 3. HSACO audit (exact, from `build/audit.txt`)

`hipcc --offload-arch=gfx906 -O3`, one code object, 14 kernels, `.text` total 15,356 B.

| kernel | VGPR | SGPR | VGPR spills | SGPR spills | scratch | LDS | .text | insts | VALU | v_dot | mem | lds_dword | s_bfe_i64 | buffer_wbinvl1 | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vj_subwave_q3_k768_l4_gemv` | 28 | 18 | 0 | 0 | 0 B | 0 B | 2340 B | 185 | 121 | 8 | 7 | 0 | 0 | 0 | PASS |
| `vj_subwave_q3_k768_l8_gemv` | 28 | 19 | 0 | 0 | 0 B | 0 B | 2368 B | 185 | 122 | 8 | 7 | 0 | 0 | 0 | PASS |
| `vj_subwave_q3_k768_l16_gemv` | 28 | 20 | 0 | 0 | 0 B | 0 B | 2322 B | 193 | 112 | 8 | 7 | 0 | 0 | 0 | PASS |
| `vj_subwave_w4_k768_l4_gemv` | 31 | 16 | 0 | 0 | 0 B | 0 B | 1376 B | 164 | 78 | 4 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_w4_k768_l8_gemv` | 31 | 16 | 0 | 0 | 0 B | 0 B | 1416 B | 162 | 79 | 4 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_w4_k768_l16_gemv` | 22 | 18 | 0 | 0 | 0 B | 0 B | 1416 B | 160 | 67 | 4 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_f8_k1280_l4_gemv` | 44 | 15 | 0 | 0 | 0 B | 0 B | 8498 B | 418 | 342 | 0 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_f8_k1280_l8_gemv` | 44 | 15 | 0 | 0 | 0 B | 0 B | 8534 B | 416 | 343 | 0 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_f8_k1280_l16_gemv` | 44 | 15 | 0 | 0 | 0 B | 0 B | 8566 B | 415 | 344 | 0 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_q3_k1280_l8_gemv` | 28 | 19 | 0 | 0 | 0 B | 0 B | 2368 B | 185 | 122 | 8 | 7 | 0 | 0 | 0 | PASS |
| `vj_subwave_w4_k1280_l8_gemv` | 31 | 16 | 0 | 0 | 0 B | 0 B | 1416 B | 162 | 79 | 4 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_w4_k1280_l16_gemv` | 32 | 16 | 0 | 0 | 0 B | 0 B | 1632 B | 160 | 85 | 4 | 6 | 0 | 0 | 0 | PASS |
| `vj_subwave_q3_act_repack_k768` | 12 | 16 | 0 | 0 | 0 B | 0 B | 594 B | 48 | 25 | 0 | 5 | 0 | 0 | 0 | PASS |
| `vj_subwave_q3_act_repack_k1280` | 12 | 16 | 0 | 0 | 0 B | 0 B | 594 B | 47 | 25 | 0 | 5 | 0 | 0 | 0 | PASS |

Worst case over the file: **max VGPR 44** (inside the 48-VGPR "stream" class, not just the 64 ceiling),
max SGPR 20, **0 VGPR / 0 SGPR spills, 0 B private segment, 0 B group segment, max `.text` 8,566 B**
(ceiling 24,576 B). `lds_dword = 0` is confirmed twice: by the project's own decoder
(`build/vj_isa_scan`, built read-only from `w11-.../core/hsaco_isa_scan.cpp`) and by the python audit
(`s_bfe_i64 = 0`, `buffer_wbinvl1 = 0`, no `s_barrier`).

Load shapes in the ISA, per Q3 work unit: `global_load_dwordx3 … glc slc` (12 B block), two
`global_load_dwordx4` (8 activation dwords), one `global_load_dword … glc slc` (group metadata), then
8 × `v_dot4_i32_i8`.

### Instruction cost per work unit (innermost loop body)

| kernel | unit B | body insts | VALU | `v_dot` | mem | **VALU/byte** |
|---|---:|---:|---:|---:|---:|---:|
| `q3_k768_l8` (`VJ_Q3_DOT8`) | 12 | 98 | 81 | 8 | 5 | **6.75** |
| `w4_k768_l8` (`W4A4_dot8`) | 16 | 50 | 35 | 4 | 4 | **2.19** |
| `f8_k1280_l16` (E4M3) | 16 | 314 | 301 | 0 | 3 | **18.81** |

Roofline ridge of the DS41 operating point (`I* = n_cu·64·f_sclk·η / BW`, 60 CU, 1.14 GHz, 715 GB/s):
**≈ 6.1 VALU/byte**. So W4A4 is comfortably bandwidth-bound, Q3 sits *on* the ridge (memory-bound at
the 1.3-1.4 GHz a 200 W MI50 actually sustains), and **FP8 is ALU-bound**: gfx906 has no
fp8→float conversion instruction, so an E4M3 element costs ~13 VALU (byte extract, exponent build,
sign, subnormal select, cvt, fma) against 1 byte of traffic. That is a property of the ISA, not of the
lane packing, and it is the machine-level reason Item #1 is right to move `wq_b` to W4: the same
geometry as W4 costs **2.19 VALU/byte** and keeps 100% of lanes at 8 lanes/row.

---

## 4. CPU parity (`build/parity.txt`)

The test compiles the *same* header the kernels instantiate, so it runs the same decode, the same unit
order, the same accumulate order, and the same butterfly tree (`LANES/2 → 1`, matching
`ds_swizzle`/`v_mov_b32_dpp`). It does not and cannot execute gfx906 code.

| check | result |
|---|---|
| `h2f` vs `ldexp` reference over all 65,536 fp16 patterns (inf/NaN excluded) | exact |
| `f8_e4m3` vs `core/quant_repacker.cpp` semantics over all 256 codes | exact |
| `q3_stripes` (masks/shifts) vs the per-element definition, 20,000 random blocks × 32 codes | identical |
| `v_dot4_i32_i8` / `v_dot8_i32_i4` semantics vs a `long` reference, 20,000 random dword pairs | exact |
| end-to-end row vs scalar FP32 reference, K=768 `VJ_Q3_DOT8`, 8 lanes | relL2 **8.6e-8** |
| end-to-end row vs scalar FP32 reference, K=768 `W4A4_dot8`, 8 lanes | relL2 **5.4e-8** |
| end-to-end row vs scalar FP32 reference, K=1280 `E4M3`, 16 lanes | relL2 **6.7e-8** |
| same for 4/8/16 lanes and K=1280 on both integer codes (9 more cases) | ≤ 1.1e-7, all PASS |

48 rows per case, random codes, random fractional zero points, random fp16 block scales, random
int8/i4 activations. relL2 is nonzero only because the emulated kernel sums in fp32 in a different
order than the double-precision reference — the integer dots are bit-exact.

---

## 5. Integration into `vj_moe_dot8.hip`

The change is **one call site per role**, no new LDS, no new barriers, and the activation staging the
kernel already does (`sm_mq`/`sm_md`, `sm_ids`, `sm_w`) stays untouched for the routed `w2` path:

1. **Pick the lane count from `D` and the expert count, once per launch** (host):
   `LANES = (K == 768) ? 8 : (K == 1280 ? 16 : 4)`, then `block = 256`, `grid = ceil(rows / (64/LANES · 4))`.
   For the DS41 routed `w2` that is 8 rows per wave and 32 rows per workgroup.
2. **Replace the body**, keeping the existing `w_qs`/`w_sc` split by pointing the row image at the
   layer's code plane and the metadata plane at `w_sc` (the geometry in `vj_subwave_dot8_common.hpp`
   §"Formats and row geometry" is exactly `336 B = 288 B codes + 48 B group-64 metadata` for K=768,
   i.e. the checklist's byte budget).
3. **Q3 activation**: add one `vj_subwave_q3_act_repack_k768` launch per token, between the existing
   `Q8_1` quant and the MoE block. It is K bytes in / K bytes out and *idempotent per token*, so it can
   live next to the other per-token prologues. Without it the inner loop needs the engine's
   8 `v_perm_b32` per 16 codes; with it, zero.
4. **Keep the bit-identity property**: the integer dot is unchanged, the per-block float expression is
   the engine's (`scale_w · x_scale · (dot − zero · Σ)`), and the reduction is the same
   `LANES/2 → 1` butterfly used by `sum16`, so a routed `w2` result can be compared A/B against kernel
   9c without a tolerance.
5. **`_Cached`/LRU variants** (`kCached = true` in the dot8 header) map onto the same code with
   `ld_w32/ld_w128` swapped for plain loads; the pipeline and unit ownership do not change.

**Landmine found while reading the two implementations (item L12 class).** `vj_sub4_dot8_gemv.hip`
computes `acc = fmaf(scale, fmaf(ds.x, dp, -zero * ds.y), acc)`, i.e. `scale·(x_scale·dp − zero·ds.y)`,
while the CPU reference `gemv_vj_sub4` computes `scale_w·x_scale·(dp − zero·Σq)`. The two agree only if
`x_ds[b].y` carries the **dequantised** block sum `x_scale·Σq`; if a producer follows ggml `Q8_1` and
fills the *raw* `s` field (which is what the CPU reference expects), the zero-point term is off by the
factor `x_scale` — a silent, large error, not a crash. This kernel uses the CPU-reference algebra with
the raw sum (`x_ds = {block scale, Σ int8}`); whatever is wired up must pin that meaning in one place.

Two things to decide at integration, both flagged in §7: the row stride (336 B and 432 B are 16-B but
not 32-B aligned, so back-to-back rows average ~2.4% sector waste; padding the stride to 352/448 B
removes it at +4.8%/+3.7% bytes) and whether `wq_b` ships as FP8 or W4 (see §3).

---

## 6. Baseline vs sub-wave, measured on the two objects

Both code objects were compiled here, offline, with the same compiler and flags.

| | baseline `vj_sub4_q3_dot8_gemv` | sub-wave `vj_subwave_q3_k768_l8_gemv` |
|---|---|---|
| rows resident per wave | 1 (whole wave64 per row) | **8** (`64/8`) |
| lanes active on the weight stream | 24 of 64 = 37.5% (native) | **64 of 64 = 100%** |
| weight load shape | 12-B-stride `dword`/`dwordx2` per 32-weight block | one `global_load_dwordx3` per block, 12 B, contiguous across the sub-wave |
| weight bytes per load instruction | ~192 B (2 merged words over 24 lanes) | **768 B** (8 rows × 8 lanes × 12 B, `glc slc`) |
| reduce steps per row | 6 (`ds_bpermute_b32`, log2 64) | **3** (`ds_swizzle` xor 4 + 2 `v_mov_b32_dpp`) |
| VGPR / `.text` | 21 / 1,124 B | 28 / 2,368 B |

The four structural wins are rows-in-flight ×8 (eight independent HBM streams per wave instead of one),
100% lane occupancy on the weight stream, one contiguous 12 B load per block instead of a strobed
32-bit pattern, and half the cross-lane reduce. What that is worth in µs/token is **not** measured —
it needs an alternating warm A/B on silicon (checklist L16), which this task was not authorised to run.
The item's `-400 to -1,000 us/tok` therefore remains an estimate, now with a cheaper kernel behind it.

## 7. Limits, and what I did not do

* **No GPU execution.** No number here is a timing. The `.hsaco` was compiled, parsed and gated; the
  parity test is a host binary. The `-400 to -1,000 us/tok` claim is untouched.
* **CPU parity scope.** It validates the packed layout, the stripe decode, the `v_dot` semantics, the
  lane partition, the reduction tree and the affine epilogue — *not* the hardware instructions. A
  wrong `v_perm_b32` constant is the classic way this class of kernel breaks; that is exactly why this
  implementation uses **no** `v_perm_b32`, at the cost of one extra multiply-free repack per token.
  `v_dot4/v_dot8` and `v_dot4/v_dot8`, `ds_swizzle` and `v_mov_b32_dpp` are the only ISA features the correctness argument
  leans on, and the latter two are the sequences production `sum16` already ships.
* **FP8 is ALU-bound** (18.8 VALU/byte, §3). It is kept because the item's third row is about `wq_b`
  geometry and 62% → 100% is demonstrated there, but it should not ship as the `wq_b` GEMV path.
  Two concrete follow-ups, both estimated from the measured body: pre-convert the activation vector to
  `f16` in the repack and use `v_dot2_f32_f16` with a SWAR pair decode (`~3.5 VALU/byte` for the normal
  exponent range) and keep the exact per-element path only for the E4M3 subnormal codes, which is
  where the current 2 compare + 2 select per element go.
* **Q3 sits on the ridge** (6.75 VALU/byte vs 6.1 at 1.14 GHz). The remaining fat is address arithmetic:
  the round loop is deliberately not unrolled (§2) so `12·u`, `32·u`, `8·u`, `4·(u>>1)` are recomputed
  each iteration — roughly 1 VALU/byte. Strength-reducing the four pointers, or hoisting the group word,
  is the next step if a silicon A/B ever shows Q3 ALU-limited.
* **The K=1280 integer geometries** are included as boundary cases (the item's "W4 94% at 8 lanes"
  row); their `LANES = 16` variants leave 8 lanes idle in the last round (75%) exactly as the table in
  §1 says, so 8 lanes is the right choice there.
* **Row stride / sector alignment** (§5) is left to the host: 336 B and 432 B rows are 16-B but not
  32-B aligned, and I did not silently pad them.

## 8. Reproduce

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w12-subwave-k768
./run_all.sh          # hipcc gfx906 compile, hsaco extraction, ISA+metadata audit, CPU parity
```

Individual steps:

```bash
/opt/rocm/bin/hipcc --offload-arch=gfx906 -O3 -std=c++17 -c vj_subwave_dot8_k768.hip -o build/vj_subwave_dot8_k768.o
python3 audit/extract_hsaco.py build/vj_subwave_dot8_k768.o build/vj_subwave_dot8_k768.hsaco
python3 audit/audit_hsaco.py build/vj_subwave_dot8_k768.hsaco
g++ -std=c++17 -O2 -o build/test_subwave_cpu test_subwave_cpu.cpp && ./build/test_subwave_cpu
```
