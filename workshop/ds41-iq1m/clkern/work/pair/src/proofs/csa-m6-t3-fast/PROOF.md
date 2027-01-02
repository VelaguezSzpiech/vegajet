# M=6 `t3` CSA ISA & Epilogue Redesign (`csa-m6-t3-fast`)

## Measured baseline (`csa/work/cards/csa-r3-lut-ab.log`, commit `5d4b716f`)
- `union + csa_m6_f32_t3` (24 heads, M=6, nwin=133, union ncmp=661):
  - `N=8 rope=1`: **108.00 us/layer** (`union` 12.1, `body` 95.9)
  - `N=4 rope=1`: **116.37 us/layer**
  - `N=16 rope=1`: **119.26 us/layer**
- Disassembly `csa/work/tmp/t3_base.txt` (58 VGPR, 72 SGPR, 15,360 B LDS, 11,780 B text) shows seven bottlenecks identical to those just eliminated in M=1 `csa-m1-h2v2`:
  1. 8 `v_cvt_f32_f16` per compressed row (lines 1466-1473) for V-update instead of `v_fma_mix_f32`.
  2. 10-VALU `e4m3_scaled8(cur_sb)` bit-decode per compressed row instead of `lds.e4m3_lut[cur_sb] * 256.0f`.
  3. Unconditional 2x `v_exp_f32` per row across all 38,112 rows (both `exp(s-m)` and `exp(sm-m)`).
  4. Per-row `* softmax_scale` instead of pre-scaling Q once in prologue.
  5. `s_waitcnt vmcnt(1); s_waitcnt vmcnt(0)` inside compressed loop (lines 1312-1314) + vector `u_ptr` load.
  6. 6x4 = 24 sequential `sincosf_local` calls in prologue, 7 intra-WG merge barriers (3 sequential `merge_one` calls despite 6 LDS merge slots!), `glc slc` HBM-bypass on 2.4 MiB workspace (fits in 8 MiB L2!), serialized `tid < 6` N-plane meta loop, and redundant LDS round-trip before inv-RoPE store.

## Redesign (`csa-m6-t3-fast`, unchanged `CsaM6Args`, grid, LDS <= 15,360 B)
1. **Inline `v_fma_mix_f32`** for both dot and V-update in compressed loop (`accumulate_kv_row3_cmp`): 0 `v_cvt_f32_f16`, 4 fewer temp VGPRs.
2. **`lds.e4m3_lut[cur_sb] * 256.0f`** for compressed block scale (0 extra LDS bytes, saves 9 VALU/row).
3. **1-exp 3-lane parallel softmax** (`nm = act && (s_in > sm_reg)`, `ev = act ? exp_le0(nm ? sm_reg-s_in : s_in-sm_reg) : 0`): halves `v_exp_f32` across all 38,112 rows, keeps zero-`v_mov` `al != 1.0f` skip.
4. **Pre-scale Q in LDS by `softmax_scale`** once in prologue; **192-lane parallel prologue RoPE** (1 `sincosf_local` site, ~2.5 KB smaller `.text`).
5. **Scalar `address_space(4)` `s_load_dword` for `u_ptr`** + `uint8_t cur_sb/nxt_sb` + peeled compressed loop.
6. **1-barrier 6-slot intra-WG merge** (kills 6 barriers!), **L2-cached workspace via `buffer_wbinvl1`** (kills `glc slc` on 2.4 MiB!), **parallel N-plane meta merge**, and **direct inv-RoPE + global store** (kills final LDS round-trip + barrier).

## Forecast and refutation
- Loop savings: 31,728 cmp rows x ~24 VALU + 6,384 win rows x ~8 VALU = ~9.5 us ALU floor -> ~10-12 us measured; epilogue/RoPE/L2-workspace ~4-5 us -> conservative forecast **-14.0 us/layer** (`108.0 -> ~94.0 us/layer`).
- **Refuted if**: any M=6 N=1/4/8/16 rope/ring head `relL2 > 1e-6` vs FP64, nondeterminism or nonzero counter, strict/compiler/CPU gate fails, or `union+csa_t3 M=6 N=8 rope=1` fails to improve by `>= 7.0 us/layer` vs baseline.

## Measured card results & model correction
- **Trial 1 (`hs_r10d`, `csa/work/cards/csa-m6-t3-fast2.log`, Card 1 A/B vs `hs_r10c`) — diagnostic**:
  - `N=8 rope=1`: `107.97 -> 101.35 us` (`-6.62 us`), `N=16 rope=1`: `120.52 -> 100.30 us` (`-20.22 us`), BUT `N=1 rope=1`: `283.01 -> 316.15 us` (`+33.14 us` REGRESSION!).
  - **Root cause (ISA audit `csa/work/tmp/r10d_t3.txt` lines 955-1006)**: 5 `__builtin_amdgcn_sched_barrier(0)` calls in `accumulate_kv_row3_cmp` forced 6 serialized single-slot `ds_read_b128` + `s_waitcnt lgkmcnt(0)` stalls per row (~120 dead cycles/row), masking the loop gain and causing +33 us at N=1.
- **Trial 2 (`hs_r10e`, `csa/work/cards/csa-m6-t3-fast6.log`, Card 2 same-lease A/B vs `hs_r10c`) — ACCEPTED**:
  - Removed the 5 `sched_barrier(0)` calls and structured 2-deep ping-pong Q reads in `accumulate_kv_row3` and `accumulate_kv_row3_cmp` -> LLVM hoisted token 0's Q (`v25..v32`) completely out of the loop (only 4 `ds_read_b128`/row, pipelined `lgkmcnt(1)`), **62 VGPR, 70 SGPR, 15,360 B LDS, 0 B spill, 9,928 B text, 0 FLAT, 0 MUL32, 0 BFE64**, `iron_rule_compiler_gate.py`: `VERIFIED_1TO1` (`hsaco_sha256 = b5dfed2bfa7c10259bb27ae3d660eb144c6e3912771fa328c975c54338521e40`).
  - Measured `union + csa_m6_f32_t3` (24h, M=6, nwin=133, union ncmp=661, `evicted_ms=0`, all `relL2 = 2.32e-7..5.74e-7` PASS):
    - `csa_m6_union alone`: `12.43 -> 12.26 us`
    - `N=1 rope=0`: `281.26 -> 271.49 us` (`-9.77 us`)
    - `N=1 rope=1`: `283.09 -> 272.03 us` (`-11.06 us`)
    - `N=4 rope=0`: `114.05 -> 107.95 us` (`-6.10 us`)
    - `N=4 rope=1`: `116.88 -> 108.00 us` (`-8.88 us`)
    - **`N=8 rope=0`**: `104.79 -> 96.22 us` (`-8.57 us`)
    - **`N=8 rope=1`**: **`108.19 -> 97.47 us`** (**`-10.72 us/layer`, `-9.9%`**; second block `108.36 -> 97.67 us`, body `95.9 -> 85.2 us`)
    - **`N=16 rope=0`**: `114.17 -> 95.35 us` (`-18.82 us`)
    - **`N=16 rope=1`**: **`119.05 -> 96.96 us`** (**`-22.09 us/layer`, `-18.6%`**)
  - M=1 `vj_ds41_iq1m_csa_m1_f32` unchanged (63 VGPR, 15,320 B text, verified `31.50 us` N=8 rope=1 on `csa-m6-t3-fast.log`).
  - Model note: actual gain `-10.72 us/layer` at N=8 (within 23% of `-14.0 us` forecast; exceeds `>= 7.0 us` acceptance bar by +53%), and `-22.09 us/layer` at N=16 where L2-cached workspace + 7-barrier epilogue eliminates the old N=16 penalty completely (`N=16` now beats `N=8` at both M=1 and M=6!).
