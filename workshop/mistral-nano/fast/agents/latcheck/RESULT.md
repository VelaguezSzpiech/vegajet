# Offline CPU Numerical & Bounds Audit: `B/joint/latent/latent.hip` vs `stock.hip`

## Verdict: PASS (Bit-Identical under Stated Contract)

Under the stated audit contract (`M = 2..12`, 256 threads, M groups only with `blockIdx.x < m`, `red.nchunk == 1`, `lat_first in {0, 256, 512}`, same `ar_cells<3>`), [`B/joint/latent/latent.hip`](/srv/dev-bulk/builds/m5n/fast/joint/latent/latent.hip) and its compiled gfx906 disassembly [`B/joint/latent/latent.isa`](/srv/dev-bulk/builds/m5n/fast/joint/latent/latent.isa) are numerically bit-identical and bounds-equivalent to [`B/joint/latent/stock.hip`](/srv/dev-bulk/builds/m5n/fast/joint/latent/stock.hip) and [`B/agents/latent/base.isa`](/srv/dev-bulk/builds/m5n/fast/agents/latent/base.isa).

> **Scope precondition:** `latent.hip` removes the GEMV fallback (`if (t >= m) return;`) and `nchunk != 1` branches (`stock.hip` lines 16 and 25). It is only valid when launched for M groups (`blockIdx.x < m`) with `red.nchunk == 1`.

---

## 1. gfx906 ISA & Arithmetic Audit (`latent.isa` vs `base.isa`)

1. **`reduce_row<1, true>` FMA and `0.0f + x` order:**
   - Both `base.isa` (lines 1765–1792, 1984–2008, 2269–2296) and `latent.isa` (`0x1908–0x1A74`) normalize `-0.0f` via `v_add_f32_e32 v, 0, x` (30 instructions) before the FMA chain, execute `e_k = 0` via `v_fma_f32 ..., 0`, and `e_k = 1..8` via `v_fmac_f32_e32`.
   - At `e_k = 9`, `latent.isa` (`0x1A54`, `0x1A68`, `0x1A74`) fuses `v_fmac_f32_e32` + `v_cvt_f16_f32_e32` from `base.isa` into `v_fma_mixlo_f16` (`op_sel_hi=[0,0,0]`, `clamp=0`).
   - Verified with `hipcc -ffp-contract=off` (`tmp/mix_test.hip` -> `tmp/mix_test.co`): LLVM emits `v_fma_mixlo_f16` for `static_cast<_Float16>(__builtin_fmaf(a, b, c))` even with contraction disabled, confirming gfx906 `v_fma_mixlo_f16` performs FP32 FMA rounding followed by FP32->FP16 conversion (double rounding), matching `base.isa` bit-for-bit. (A synthetic double-rounding boundary witness `a=0x39fffc00, b=0x3f800000, c=0x3f802000` is documented in `cpu_audit_test.cpp`.)

2. **`ar_cells<3>` exchange & rank-order sum:**
   - Both invoke `vegajet::m5n::ar_cells<3>(ar, t, v)` ([`vj_m5n_ar.hiph`](/srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_ar.hiph)).
   - Cell index `at = (t << 10) | tid` (`tid < 256`), `global_load/store_dwordx2 ... glc slc`, timeout thresholds `> 50000000ull` (`0x2faf081`) and `> 1250ull` (`0x4e2`), `*a.status` atomic handling, and rank-order sums (`me=0`: `((0+v)+x0)+x1`, `me=1`: `((0+x0)+v)+x1`, `me=2`: `((0+x0)+x1)+v` at `latent.isa` `0x1DF0–0x1E10`) all match `base.isa`.

3. **3-way `wave_add(v[e] * v[e])` XOR butterfly (`32, 16, 8, 4, 2, 1`):**
   - **XOR 32:** Both `base.isa` (`0x923C–0x925C`, `0x9360–0x9370`, `0x93D8–0x93E8`) and `latent.isa` (`0x1E1C–0x1E5C`) execute `v_mul_f32` -> `ds_bpermute_b32((lane ^ 32) << 2)` -> `v_fmac_f32_e32` (`fma(v, v, p)`). Explicitly using `__fmaf_rn(v[e], v[e], p)` in `latent.hip` is necessary; replacing it with `(v*v) + p` diverges by 1 ULP on e.g. `v_self = 0x3f800800 (1 + 2^-12)`, `v_partner = 0x39800000 (2^-12)` (`fmaf = 0x3f801001` vs `mul+add = 0x3f801000`).
   - **XOR 16:** Both use `ds_bpermute_b32((lane ^ 16) << 2)` + `v_add_f32`.
   - **XOR 8, 4, 2, 1:** `latent.isa` replaces `ds_bpermute_b32` with `v_mov_b32_dpp` (`row_mask:0xf bank_mask:0xf`, `bound_ctrl:0`, full `exec = -1`):
     - XOR 8: `row_mirror (0x140)` -> `row_half_mirror (0x141)` (`(i ^ 15) ^ 7 = i ^ 8`) + `v_add_f32`
     - XOR 4: `row_half_mirror (0x141)` -> `quad_perm:[3,2,1,0] (0x1b)` (`(i ^ 7) ^ 3 = i ^ 4`) + `v_add_f32`
     - XOR 2: `quad_perm:[2,3,0,1] (0x4e)` (`i ^ 2`) + `v_add_f32`
     - XOR 1: `quad_perm:[1,0,3,2] (0xb1)` (`i ^ 1`) + `v_add_f32`
   - All DPP reads have >= 2 intervening VALU instructions (interleaved 3-component scheduling), avoiding gfx906 DPP data hazards.

4. **Fences, `lds_sq`, normalization, and `store_q8_lane`:**
   - `lane == 0` writes `lds_sq[wid]`, `lds_sq[4+wid]`, `lds_sq[8+wid]`, followed by `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier;` (`0x1F78–0x1F7C`) before `ds_read_b128` (`0x1FCC–0x1FDC`) and `s_waitcnt lgkmcnt(0)` (`0x205C`).
   - Moving `ar.x` stores after `__syncthreads()` (`0x1FB0–0x1FC0`) has no semantic impact because `ar.x` is not read by any thread in the kernel and disjoint rows are written per workgroup `t < m` before `s_endpgm`.
   - `total` sums `0.0f + lds_sq[0] + ... + lds_sq[11]` left-to-right, then both ISAs compute `fma(total, 0x3aaaaaab, eps)` (`v_fmac_f32_e32`), identical `sqrtf` + reciprocal (`1.0f / sqrt`), `(v_sel * inv) * g` (`0x21AC–0x21B0`), `norm.out` store, and `fastm::store_q8_lane` (`0x21CC–0x23C8`).

5. **Addressing & Bounds (`M = 2..12`, widths `1344`/`1376`, padded `y_q_cols`):**
   - `t10 = (t << 3) + (t << 1) = 10*t`; wave lanes `10..63` clamp `k_idx = 0` so no OOB reads occur on `tokref`/`w`.
   - `off_l = ((ref << 1) + ref) << 10 = ref * 3072` (matches `reduce_row<1, true>` 32-bit byte offset for `ref < 1,398,101`; for `M <= 12`, `ref < 480`). `pk = part + off_k` uses 64-bit scalar add, `tid4 + {0, 1024, 2048} <= 3068 < 3072`.
   - `gamma` preload is guarded by `has_mine = (lf == 0 || lf == 256 || lf == 512)` with 64-bit base + `tid4`, reading `gamma[lf + tid]`.
   - `ar.x` byte offset `size_t((((m << 2) + t) << 1) + ((m << 2) + t) << 8) << 2 = (m * 3072 + t * 768) * 4`, with `s9 = 0` verified before `s_lshl_b64` at `0x1E44`/`0x1F94`.
   - `norm.out` uses 64-bit `size_t(t) * up.y_stride + tid` and `store_q8_lane` uses 64-bit `size_t(t) * up.y_q_cols + up.rows + tid` (`up.y_xd` at `at >> 5` for `tid & 31 == 0`).
   - `latent.isa` uses 0 `flat_*`, 0 vector `v_mul_lo_u32`, 0 `v_bfe_u64`.

---

## 2. Files & Verification Logs

- CPU numerical & bounds audit test: [`cpu_audit_test.cpp`](/srv/dev-bulk/builds/m5n/fast/agents/latcheck/cpu_audit_test.cpp)
- ISA structural audit script: [`isa_audit.py`](/srv/dev-bulk/builds/m5n/fast/agents/latcheck/isa_audit.py)
- CPU audit output log: [`cpu_audit.log`](/srv/dev-bulk/builds/m5n/fast/agents/latcheck/cpu_audit.log)
- ISA audit output log: [`isa_audit.log`](/srv/dev-bulk/builds/m5n/fast/agents/latcheck/isa_audit.log)

### Commands Run & Observed Results

1. `bash "$B/verified-build" latcheck-mix-test "$D/bin/hipcc" --offload-arch=gfx906 --genco -O3 -ffp-contract=off -std=c++17 -x hip tmp/mix_test.hip -o tmp/mix_test.bundle` and `latcheck-mix-unbundle` (`rc=0`, `1737/1737`): confirmed `v_fma_mixlo_f16` emission under `-ffp-contract=off`.
2. `bash "$B/verified-build" latcheck-cpu-build g++ -O2 -std=c++17 -Wall -Wextra -mfma cpu_audit_test.cpp -o tmp/cpu_audit_test -lm` (`rc=0`, `1737/1737`) and `./tmp/cpu_audit_test`:
   - `PASS: 99 randomized/structured matrix cases (M=2..12, lf=0/256/512, widths=1344/1376/1408, me=0..2) bit-identical.` (guard bands intact, zero OOB)
   - `PASS: adversarial -0.0f / zero-scale / cancellation case bit-identical.`
   - `COUNTEREXAMPLE (XOR-32 FMA vs MUL+ADD): v_self=0x3f800800 v_partner=0x39800000 -> fmaf=0x3f801001 vs mul+add=0x3f801000 (1 ULP diff)`
   - `INFO (v_fma_mixlo_f16 double-rounding boundary): a=0x39fffc00 b=0x3f800000 c=0x3f802000 -> fp32->fp16=0x3c02 vs exact->fp16=0x3c01 (gfx906 v_fma_mixlo_f16 uses fp32->fp16, matching base.isa)`
   - `PASS: exhaustive addressing check for M=2..12, t<M, ref=0..479.`
3. `python3 -B isa_audit.py`: all 17 ISA checks `PASS` (`0 flat_*`, `0 v_mul_lo_u32`, `0 v_bfe_u64`, 34 `v_add_f32 v, 0, v`, 3 `v_fma_f32(...,0)`, 24 `v_fmac_f32` reduce, 3 `v_fma_mixlo_f16`, 3 XOR-32 `v_fmac_f32` in both ISAs, exact DPP counts, `0x3aaaaaab` FMA, `vmcnt(0) lgkmcnt(0) + s_barrier`, timeout constants `0x2faf081` & `0x4e2`).
