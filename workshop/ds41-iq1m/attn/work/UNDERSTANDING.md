# attn lane — 6-row dense projections (round 23, 2026-12-24)

## Where the part sits
- Goal: 6-row verify step (1 real + 5 drafts) in 18 ms = 450 us/layer for everything; dense alone is 267 us/layer now (`COMMON.md:534`).
- `PLAN-200.md:75-86` Phase 2 target table: attn (attention/q/output/shared) 50 us/layer. NOTE: below the 58.9 us FP32 FMA floor of dense alone on 60 CUs at 1.72 GHz (390.07M FMAs/6.60 TFMA/s); 50 us cannot include exact FP32 dense at M=6 unless it means overhead above reads or allows an optional lower-precision path (UPDATE 41).
- Flow calls per layer per rank (`src/core/ds41_iq1m_flow_m6.hpp:695-740,1023-1180`):
  qa_kv Q8_0 1792x5120 (prepare site); qb Q5_K 12288x1280 (`:1034`); oa Q5_K 3x1024x4096 (`:1110`); ob Q5_K 5120x3072 (`:1128`); shared_gu Q5_K 2x768x5120 (`:1160`); shared_down Q5_K 5120x768 (`:1177`).
  Grids frozen in `work/IFACE-6ROW.md`: q5k 16 rows/WG (`((rows+15)>>4)*256`), q5k_gu 4 rows/WG (`((rows+3)>>2)*256`), q8_0 8 rows/WG (`((rows+7)>>3)*256`), block 256.
- My file: `src/ops/kernels/vj_ds41_iq1m_dense_m6_f32.hip` (v6 commit b1fe7374, merged main 08119e7a). Symbols: `dense_q5k_m6_f32`, `dense_q5k_gu_m6_f32`, `dense_q8_0_m6_f32` (`:744,829,887`).

## Measured blocks and floors (rank 0, synthetic probe `main/work/t65/ap6.log`, v6 object d5554c20)
| shape | bytes | read floor @862 GB/s | FMA floor M=6 @6.6 TFMA/s | M=1 | M=6 |
|---|---:|---:|---:|---:|---:|
| qb 12288x1280 Q5_K | 10,813,440 | 12.55 us | 14.25 us | 41.19 | 54.95 |
| oa 3x1024x4096 Q5_K | 8,650,752 | 10.04 us | 11.40 us | 39.32 | 51.00 |
| ob 5120x3072 Q5_K | 10,813,440 | 12.55 us | 14.25 us | 42.06 | 57.90 |
| shared_gu 2x768x5120 Q5_K | 5,406,720 | 6.27 us | 7.13 us | 30.15 | 41.81 |
| shared_down 5120x768 Q5_K | 2,703,360 | 3.14 us | 3.56 us | 16.61 | 22.60 |
| qa_kv 1792x5120 Q8_0 | 9,748,480 | 11.31 us | 8.31 us | 23.84 | 38.79 |
| **total** | **48,136,192** | **55.84 us** | **58.90 us** | **193.17** | **267.06** |
Source: `ap6.log:32-36` (M=1..4 = 193.17/195.86/203.52/251.42 us); floors from `PROOF.md` v4 (HBM) and exact FMA count 65,011,712 weights x 6 = 390,070,272. Measured 4.8x read floor and 4.5x FMA floor.

## ISA arithmetic (built v6 `work/build/dense_m6_v6.isa`, static counts)
- `.text`: q5k 12,288 B (2437 instrs), q5k_gu 16,896 B (3299), q8_0 7,668 B (1508); VGPR 48/48/41, LDS 12,800/12,800/12,288 B, 5 waves/SIMD (compiler jsons in `src/proofs/attn-dense-m6-v6/`). q5k_gu exceeds the 16 KiB L1I guidance.
- q5k M=6 K-pair loop (204 FMA incl 12 min-term): 564 static instrs = FMA 204 (36%), cvt/scale 80 (14%), bit extract/shift 88 (16%), LDS 31, VMEM 16, waits 36, barriers 2, DPP 9, branches/exec 26, other 72. SmallM (M<=3) loop: 443 instrs, FMA 92. q8_0 M=6 loop: 228 instrs, FMA 96, waits 16, LDS 15.
- Derived dynamic estimate: ~18.1M wave-instructions/layer at M6; at 1 wave-instr/cycle/CU x 60 CUs x 1.72 GHz = 103.2e9/s -> **~176 us issue floor**; measured 267 us (~66% issue efficiency; rest waits/tails/launch). Decode+loads are ~2x the FMA work, so cutting per-weight decode instructions is the main structural lever; at M=6 additional rows add only ~74 us vs 49 us FMA.
- Per-launch overhead: each flow launch uses AQL barrier (`core/ds41_iq1m_kfd_backend.cpp:26-28`), and probe repeats one kernel; six dense launches/layer may carry ~10-30 us fixed cost. Small shapes are 4-6x above floor (tail + launch + short K).
- `NOTE`: probe uses `barrier=true` per launch (`tools/iq_attn_m6_probe.cpp:143-188`), so it includes serialized launch+barrier; real flow also barrier=true.

## Dead ends and traps touching this part
- Repeated M1 launches: 739 us vs 267 us M6 (`ap6.log:32`) — never go back. M=1..3 path always runs 3 tokens; M=4/5 run full 6-token loop (`ap6.log:36`, `COMMON.md:534`) — specialize M=1/2/4/5 later.
- v4=259, v5=270, v6=267 (`COMMON.md:534`): occupancy/LDS 5 WGs (v6) did not help; small trims inside same loop are capped. Hoisting `unpack_scale` is bit-exact but small.
- `DIAGNOSIS.md`: stream/ahead/twin/gu/xtile/five all rejected (spills, x4/wait, LDS). Never revert to their variants.
- `gfx906-mi50-isa.md`: single vmcnt, no untracked inline asm loads/manual vmcnt>0, avoid 40 waves/CU, keep L2-cached activations; <=40 VGPR target, 48 max, or up to 64 only if LDS limits to <=4 waves/SIMD (`COMMON.md:540`).
- ROCm 6.4.1 vector-element bit_cast bug (`COMMON.md` 28g) — copy lane to scalar first.
- Exactness: probe requires relL2 <=1e-6 vs M=1 FP32 (`tools/iq_attn_m6_probe.cpp:158-160,272-302`); shared_gu clamp scale realistic 1/524288 avoids artificial cancellation; gate clamp from above only.
- Heat: 150 ms rest before each timed batch (`iq_attn_m6_probe.cpp:58`).

## Working commands (from v6 logs/scripts)
- Iron Rule: `cd src/proofs/<slug> && ../../../../gate/math_engine/iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json`; merge check from lane root: `python3 gate/merge_gate.py src iq1m/main HEAD`.
- Strict gate: `python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 48 --gate-bin-dir $PWD/bin --src ../src/ops/kernels/vj_ds41_iq1m_dense_m6_f32.hip --kernarg-map build/<x>.kernargs <hsaco>` (no `--audit`; separate audit).
- Compiler gate: `python3 -B gate/math_engine/tools/iron_rule_compiler_gate.py --hw gate/math_engine/specs/hw/3x_mi50_gfx906.json --hsaco new.hsaco --baseline-hsaco old.hsaco --proposal <compiler.json> --actual-block 256`; custom constraints like v6 (`max_vgpr 48`, `max_lds 12800`, `min_waves 5`).
- Build: `export ROCM_PATH=/opt/rocm-6.4.1 PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH; hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o b.bundle src/ops/kernels/vj_ds41_iq1m_dense_m6_f32.hip; clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=b.bundle --output=dense_m6.hsaco --unbundle`.
- CPU check: `tests/test_iq_dense_lanes.cpp` via `attn/work/cpu.sh` (ASan/UBSan, ggml one-hot + FP64 oracle, <1 min).
- Probe: `./iq_attn_m6_probe --cpu`; on cards through `card.sh -c 1 -t 180 NAME -- ./iq_attn_m6_probe --gpu <full-hs-dir>` (card.sh handles lease/guard; prep full dir with 3-col SHA256SUMS).

## Plan (best ideas first)
1. **v7 decode/layout trim (same file, same ABI/grids)**: hoist duplicate `unpack_scale` (bit-exact, saves 4 calls/loop), factor per-8-weight scale out of inner FMA (replace 8 mul with 1-2 FMA per row-group; relL2 must pass 1e-6), trim redundant waits/sched ops, specialize M=4/5 loops. Forecast -25..-45 us/layer (-5..10%); refuted if dense M6 total not below 267 by >=10 us or parity/loss fails.
2. **v8 bigger structure: batch LDS x reads / register budget**: preload all 6 token float4 x for a half (24 VGPR, launch_bounds 4 w/SIMD = up to 64 VGPR) to remove per-token `lgkmcnt` waits (12->4 per loop); keep 16 rows/WG grid. Forecast -20..-40 us/layer; refuted if probes/gates fail or no gain vs v7.
3. **Q5_K layout repack (needs loader coordination)**: lane-major 12 B/16 weights (no duplicated 16 B header/8 B qh), pre-split 6-bit scale/min next to lane; same 176 B block; would cut bit/decode ~2x and L1 traffic. Forecast -60..-90 us/layer; requires loader owner + all dense consumers (M1/prefill) updated; not solo.
4. **Q1_0-style table?** Not applicable: dense is Q5_K/Q8_0, formula y=scale*dot-min*sumx; no 2-bit pattern.
5. **Optional Q8-activation / v_dot4 path** only as separate measured-loss option (UPDATE 41); FP32 stays default; below FMA floor but not allowed silently.

## Unclear / looks wrong
- PLAN-200 `attn 50 us/layer` is below dense FP32 FMA floor (58.9 us); clarify whether target is overhead beyond reads or assumes int8/Q8 path.
- Probe repeats the same weight tensor 40x; shared_down (2.7 MB) and shared_gu (5.4 MB) fit 8 MiB L2 after first iter, so their warm probe time may understate cold per-layer HBM traffic (still issue-bound by 4-6x).
- UPDATE 44/45 quote dense totals 255/259/267/270 across runs: ~±3% card/noise; compare same card in one job.
- `vj_ds41_iq1m_dense_m6_f32` q5k_gu .text 16,896 B >16 KiB L1I guidance though gate max was raised to 20,480 in v6 proof; measure cold-loop effect before assuming.
