# Eliminate 40x M=1 `csa_m6_union` Launches at Long Context via `kCsaM6FlagRawSel` (`csa-m1-rawsel`)

## Problem & Measured Baseline (UPDATE 65 / 68)
- Whole-step `pos=1200` vs `pos=16` (`main/work/cards/g1-t1200.log` vs `i1-x16.log`, `m=1`):
  - `pos=16`: `prep=782 idx=3 attn=7430 rtr=317 ffn=5517 head=754 | total=15.00 ms`
  - `pos=1200`: `prep=1584 idx=674 attn=9316 rtr=602 ffn=5602 head=773 | total=18.71 ms`
  - Attention delta at `pos=1200`: **+1,886 us** (+47.2 us/layer across 40 layers).
- Every layer at `pos=1200` has `cv_max > 512` (1200 on L0..19, 600 on L20..39), so `enqueue_rank_attention` launches `vj_ds41_iq1m_csa_m6_union` **40 times/step** on all 3 ranks (`7.33 us/layer` warm in `csa-m1-h2v2.log`; ~9-12 us/layer cold with AQL barrier and GTT read = **~360-480 us/step**).

## Mathematical Equivalence
- At `m == 1` with `cv_max > 512`, `select_index` (`vj_ds41_iq1m_idx_select_m6` for `512 < n < 32768`, `vj_ds41_iq1m_radix_emit_m6` for `n >= 32768`) emits `kth = min(512, n) = 512` strictly ascending, distinct `int32_t` indices in `[0, cv[0])` (`<= 1,048,575`).
- Therefore every raw `int32_t` entry has `(uint32_t(entry) & 0xFFFFFu) == uint32_t(entry)` — bit-for-bit identical to the lower 20 bits produced by `vj_ds41_iq1m_csa_m6_union` (`(1u << 20) | idx20`).
- Adding `kCsaM6FlagRawSel = 4u` (bit 2 of `CsaM6Args.flags`, unchanged 168 B ABI) lets `vj_ds41_iq1m_csa_m1_f32` read `ncmp = a.cv[1]` (clamped to `kCsaM6MaxUnique`) in its prologue and keep its inner loop 100% unchanged (`u_ptr[ci] & 0xFFFFFu`).
- In `core/ds41_iq1m_flow_m6.hpp`, when `m == 1 && use_csa_m1 && need_union && use_raw_sel`, `vj_ds41_iq1m_csa_m6_union` is skipped completely (0 launches/step) and `ca.union_entries = stage_va + FlowM6Layout::kStageSelOff` (already read directly by `csa_m1_f32` for sinks/rope from the same coherent `host_stage_` page; 2 KB = 32 cache lines fetched once into L2).
- Guarded by `VJ_FLOW_CSA_M1_RAWSEL` (default `1`, set `0` for same-binary alternating A/B verification).

## Whole-step Impact & Refutation
- Impact: **40 layers × 7.3 us/layer (warm floor) = 292.0 us/step** (expected cold whole-step gain **~350–480 us/step** at `pos=1200`, 0 regression at `pos=16`).
- **Refuted if**: `VJ_IQ_EXACT=1` fails at `pos=16` or `pos=1200` (`relL2 > 5e-6` or token mismatch), strict/compiler/CPU gates fail, `--no-fallback` launch trace still shows `csa_m6_union` at `m=1 pos=1200`, or 41-rep alternating whole-step A/B at `pos=1200` improves by `< 200 us/step`.

## Verification Status (as of UPDATE 71, 20:23 — cards down after card 2 reset)
- **Offline gates PASS**:
  - `vj_hsaco_gate` PASS (`0 B spill`, max 63 VGPR)
  - `vj_strict_gate.py --max-vgpr 64` PASS (`vj_ds41_iq1m_csa_m1_f32`: 63 VGPR, 71 SGPR, 14,800 B LDS, 0 SCR, 15,364 B text, 0 FLAT, 0 MUL32, 0 BFE64)
  - `iron_rule_compiler_gate.py`: `VERIFIED_1TO1` (`hsaco_sha256 = 9d83548769413a6e5486e375f619d1f2a101bb125774c0918c35b29d88278a3e`)
  - CPU `test_iq_csa_m6` PASS (including `kCsaM6FlagRawSel` M=1 cases vs FP64 reference, `relL2 < 1e-6`)
  - CPU `test_iq_flow_m6` PASS (verifying 0 `csa_m6_union` launches and `kCsaM6FlagRawSel` set when `m=1, use_csa_m1=true, use_csa_m1_rawsel=true`)
- **Card runs completed before 20:22 outage**:
  - Card 1 `csa-r10g-check.log`: `hs_r10g` PASS (`M=1 N=8 rope=1 = 31.68 us`, `N=16 = 31.17 us`, `relL2 <= 4.69e-7`, `evicted_ms=0`)
  - 3-card `csa-rawsel-1200.log` (`D1`, `pos=16`, `--no-fallback`, `VJ_IQ_EXACT=1`, `REPS=41`): `med_step=15.06 ms (p25=15.03..p75=15.09)`, `EXACT logits relL2=7.11e-7 PASS`, `evicted_ms=0`
- **Card run PENDING (UPDATE 71 — cards down since 20:22)**:
  - 3-card `pos=1200` 41-rep alternating A/B (`VJ_FLOW_CSA_M1_RAWSEL=0` vs `1`, `VJ_IQ_PAUSE_SEC=45`, `VJ_IQ_EXACT=1`, `--no-fallback`) — ready to run via `csa/work/step/rawsel/iq` as soon as cards return (and automatically tested by `overnight/staging`).
