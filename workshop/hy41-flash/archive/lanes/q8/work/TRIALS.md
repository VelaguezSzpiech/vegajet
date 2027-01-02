# TRIALS
- 22:41 to 22:53 CPU: nine forms (l4 l8 l16 m8 m16 f1x3 f4x2 f8x2 f16x3) on the emulator against double: relL2 8e-8 to 2.6e-7, guard pages clean.
- 22:50 CPU: gate | up with ONE wave per group gave relL2 1.04 (silently wrong): the plan now refuses it, the test checks the refusal.
- 22:5x compile: loop form at 40 registers spilled 43, at 48 spilled 8, because of a register swap for odd record counts; own code for the odd case: 42, no spill.
- 22:58 first card.sh call: refused (no -d), nothing ran. My wrapper printed rc=0 from an echo; no log, no result.
- 23:05 CPU: against the plain kernel vj_hy41_dense on real weights, 11 tensors of layers 5 and 40: relL2 <= 2.7e-7 (work/real.sh).
- 23:06 r1 (card 0, commit b2fa135f) MEASURED, arguments in card memory, median of 5: attn_gate 23.02 us (95 % of the read floor), attn_output 24.02 (91 %),
  q_b 8.97 (81 %), full gate 63.4 (100 %). Table: python3 -I table.py cards/r1.log. Memory error counters unchanged.
  Forecast floor + 3.5 us was too high for many tiles (over floor: 1.1 to 2.4) and too low for few tiles (q_a 4.2, stack 4.6, r_down3 5.6).
  DEAD: this form without a split for 8 to 12 tiles: stack 7.58 against 7.18, r_down3 7.59 against 6.45 of kexp's loop.
  DEAD: l8 for attn_output: spread 24.65..52.93 us in one of two modes. l16: 23.88..24.65.
  DEAD: 16 waves where many tiles exist (attn_gate l16 24.23 against l4 23.02).
  FLAW of the probe: its norm counted untouched gaps (7.0) of k_b and v_b, so relL2 2.9e-9 there is no evidence. Fixed for r2.
  FLAW of the baseline: kexp's loop ran with 240 groups only. r2 also runs 120.
- 23:16 r2 (card 1): NO RESULT, slot wasted, my fault. hsaco_gate.o held the old gate table, the loader refused x2. probe.sh now rebuilds it, and --cpu runs the loader's check.
- CORRECTION of r1: kexp's loop at 120 groups with arguments in card memory gives 23.45 us (attn_gate) and 24.57 us (attn_output), MEASURED in
  kexp/work/cards/pack_3.log. Against that the new form gains about 0.4 to 0.6 us there, not the 2.2 of the r1 table. r3 runs the full grid in one job.
- 23:19 r3: cancelled while waiting (gpuq cancel, rc=1 in CARD-LOG), lane paused by the coordinator. Nothing ran.

## Astra round 1, 23:47
- CPU MEASURED: work/emu.sh (bulk emu6.log) 110 matrix checks PASS, max relL2 2.79e-7 vs double including subnormal scales and x2/x3/x4/x6. vj_strict_gate + SHA matches for all 16 arms. Extra grid proof pre3.py caught full 16384x3072 gate deliberately refused at 120 and 180 groups: too many rows for 1024 LDS floats. Dry run 6light stopped as it should. a4fb52ea accepts just these two refusals; f4f57920 rejects nonfinite errors instead of hiding NaN in max.
- DERIVED Iron Rule b18314db: move router groups first to overlap choice with independent products, 50 to 42.5 us, 307.5 us per token, 47 VGPR and zero spill in both variants. No card evidence yet. BF16 only for exact routers.
- DERIVED Iron Rule 0193b63c: direct native layout absorb and values with rotary and sigmoid included; 8.86 / 9.10 us weighted targets, 237.3 us per token vs plain, no repack.

- 23:51 CPU MEASURED router probe: 36 launches, F32 and exact BF16, six grids each, guard pages, identical bits vs unrotated, worst relL2 1.72e-7 to double. FFN 99 with rotation PASS 60 tie cases exact and NaN ids valid (ties.sh). ffn2 on its own card reports 31.19 us F32 and 30.59 BF16, 54/44 percent of 862 GB/s; keep same-job delta gate.
- 23:54 CPU MEASURED native head roles: guard pages 10/11/21/22/32 heads, worst key 8.1e-8, rotary 3.8e-8, values 1.1e-7 vs double. Strict 21..23 VGPR no spill. Full step control rejected by strict source scan due to unrelated peer asm. plain_heads.sh compiles the two exact plain kernels alone, strict PASS. Dry run round_a.sh --cpu PASS incl all SHA sizes and manifests. Queued work/cards/round_a.log (r3, rotated router and native head products) at 23:54, no duplicate.
- 00:01 MEASURED synth step3 21s stamps KERNARG=1, sum of per-layer slowest cards: q_a+kv_a+gate 1526 us, q_b 895, k_b 790, values 446, out 1110, ffn_in 2057, ffn_out 724. Aggregate differs from whole slowest rank.
- 00:04 native short role strict 36..38 VGPR 0 spills, first HIP build failed template memcpy, first emulator run rejected 8192x1024 baseline at 120 groups; corrected to use the engine grid increment by 60 until legal. short3.log and short_cpu.log PASS. Role v1 72 guarded cases across 3 formats CPU exact, max relL2 1.73e-7, strict FAIL 9/3/3 spills (40/16/16 B) for Q8/BF16/F32. Correcting row-counter uniformity.

- 00:06 v2 role wave-uniform row partitions PASS. Q8/BF16/F32 45/44/42 VGPR, text 1036/852/776, LDS 3072, no spills, 72 exact cases, relL2<=1.73e-7. Heads rebuilt byte-identical.
- 00:13 CPU MEASURED 198 native versus role/fixed launches on 18 shapes exact, <=1.32e-7 vs double. VERIFIED-PART1 real test 20 matrix samples worst 1.39e-7 vs double, all <=1e-6 vs plain. Engram 440 subnormal scales; dense gate 417, up 437. Correction: previous real.sh selected an older Hy4 file, not Hy4.1. Rerun on VERIFIED-PART1 layers 5 and 40 PASS 22 tensors <=2.55e-7 vs plain and <=1.97e-7 vs double.

- 00:17 round_a MEASURED card 2: BOTH Q8 sweeps PASS (excludes gaps, 1/16 FP16 subnormal scales), max relL2 2.1e-7 to double, RAS unchanged. python3 -I paired.py cards/round_a.log gives all paired medians and shares vs 862 GB/s; percentages printed by probe itself use old 840. Code placement GTT/VRAM, args VRAM: q_a+kv_a+gate m8 29.47/29.37 us (93%), b1 179 groups 30.44/30.28 (90%); out_w l16 23.81/23.81 (90%) vs native 26.24/26.12. q_b_w f8x2 8.81/8.78 (81%). K f1x3 22/32 heads 4.83/6.59 us; V f4x2 22/11 5.97/4.20 us (VRAM code; dots only). GTT vs VRAM code almost no difference in warm times. Full gate 63.25 us 845 GB/s below BF16 head 881 despite contiguous loads.
- REFUTED split form: q_a x3 7.00 vs 7.0 forecast and 7.16 native; routed_down x2 9.38 vs 8.5 forecast, 9.07 native. Last-group partials cost most of the benefit. DEAD for these shapes.
- round_a overall rc=1: dev.open in router probe failed after two complete Q8 processes. Error details were discarded, so cause not known. No timing for router and native heads. Explained via card.sh. Round B puts all three comparisons into one process and arena per code placement, prints exact error, bounded retry only if VRAM budget blocked after the prior process.

## Neon Round 1, 01:32 (commit 6454f91c, attn_stream1)
- Step 1-2 MEASURE/RANK (`synth/work/cards/step8.log`, `ffn+dense+screen`, pos=0..65, VRAM code+args): attention matrices = 3833.9 us vs 2275.6 us kWhole floor @862 GB/s (gap 1558.3 us; TARGETS.md 2123 us assumes balanced split). Breakdown: q_a+kv_a+gate 1249.4 + index_k 60.1 (gap 281.5), q_b 617.9 (gap 362.0; +q480 = 417.3), k_b 540.9 (gap 444.9, 5.6x floor), values 360.2 (gap 232.2; old v16 regressed to 464.5), out 1005.4 (gap 237.7).
- CPU MEASURED (`work/cpu_attn_stream.log`): 40 guarded real-weight (VERIFIED-PART1 layers 1 & 30 + injected FP16 subnormal scales) emulator checks PASS across all 19 new kernels in `ops/kernels/vj_hy41_q8_attn.hip` + rebuilt `short/all.hsaco` + `qk.hsaco`. Strict gate PASS: all 19 kernels 26..38 VGPR (6-9 waves/SIMD), 0 spills, 0 flat, 0 `v_fma_mix`, text 888..3252 B.
- CARD MEASURED (`work/cards/attn_stream1.log`, card 0, `rc=0`, 1s card time, VRAM code + VRAM kernarg, 21 alternating rounds x 16 dispatches over >48 MiB weight rings, host VRAM allocation-span check before first launch, 1/16 FP16 subnormal scales, worst relL2 1.39e-7 vs double, ALL bit-exact arms memcmp==0 on GPU!):
  - Forecast (`proofs/hy41-q8-attn-stream`): 3834.2 -> 2943.8 us (-890.4 us). Measured in probe: 3989.2 -> **3439.6 us** (-549.6 us, **100% BIT-EXACT** suite) and **3173.8 us** (-815.4 us, **NATIVE FAST** suite, <=1.33e-7 vs double).
  - **Stage A (`q_a+kv_a+gate+index_k`, BIT-EXACT)**: win `nb12_g120` 33.19 -> `nb12_g180` **31.58 us** (86.7%, -1.61 us/L; `attn_in_32` 31.89, `attn_in_16` 32.31); spr `nb12_g120+ik` 27.48 -> **`attn_in_16` (g=284, 4 segs incl index_k) 21.80 us** (78.9%, -5.68 us/L, beats best `nb12_fused_g300` 23.01 by 1.21 us/L!). Total Stage A: **-116.5 us** bit-exact (vs -156.2 forecast).
  - **Stage B `q_b` (BIT-EXACT, `3f659226` confirmed bit-exact on gfx906!)**: win `nb8_g120` 17.29 -> `nb8_g480` 12.17 -> **`short_q4` (g=352) 11.01 us** (64.6%, -6.28 vs g120, -1.16 vs g480); spr 10.97 -> 8.42 -> **`short_q4` (g=176) 7.43 us** (-3.54 vs g120, -0.99 vs g480). Total `short_q4`: **-230.9 us vs step8**, **-46.7 us on top of step9 +q480**.
  - **Stage B `q_b+k_b`**: win `nb8_120+absorb` 30.39 -> **`q4+k_exact32` 19.67 us (BIT-EXACT!, k_exact32 ~8.66 vs absorb ~13.10)** -> **`q4+ks16_64` 16.10 us (ks16_64 ~5.09 us, -2.0 us vs old k8!)**; spr 22.61 -> **`q4+k_exact32` 13.59 us (BIT-EXACT!, k_exact32 ~6.16 vs absorb ~11.91)** -> **`q4+ks16_32` 11.11 us (ks16_32 ~3.68 us, -1.2 us vs old k8!)**. Total Stage B: **-429.8 us** bit-exact (`q4+k_exact32`), **-566.7 us** native fast (`q4+ks16`).
  - **Stage D1 `values`**: win plain 11.62 (`v16_old` 13.68 SLOWER!) -> **`v_fast_32` (g=176) 7.97 us** (-3.65 us/L); spr plain 7.54 (`v16_old` 8.73 SLOWER!) -> **`v_fast_32` (g=88) 5.89 us** (-1.65 us/L). Total `v_fast_32`: **-129.3 us** vs plain (beat -107.1 forecast!).
  - **Stage D2 `out`**: win `row1_g120` 28.21, `row1_g240` 28.17 (flat); spr `row1_g120` 16.26, `row1_g240` 16.12 / `out_s16` 16.13 (flat).
- **DEAD ENDS (REFUTED in `attn_stream1.log`)**:
  - **DEAD**: 1-WG-per-head fused `q_b+k_b` (`qk_256` 39.85/39.80, `qk_512` 24.49/23.79, `qk_1024` 21.22/21.45, `qk_p256` 44.33/43.83, `qk_p512` 27.35/26.52 us). Cause: 22/11 groups leave 63-82% of CUs idle (identical 21.2/21.5 us on 22 vs 11 heads proves 100% CU-bound). Slower than both `q4+ks16` (16.10/11.11) and bit-exact `q4+k_exact32` (19.67/13.59).
  - **DEAD**: `vj_hy41_q8_v16` (13.68/8.73 vs plain 11.62/7.54; also +104 us slower in synth step8). Cause: reloads `lat[h]` every row with no pipelining.
  - **DEAD**: 64-lane `v_exact_{16,32}` (11.96/12.76 win, 7.81/10.02 spr vs plain 11.62/7.54). Cause: scalar/dword loads + `expf` + 6-step `wsum_xor` cannot beat plain's 1408-group occupancy.
  - **DEAD**: higher grid / fixed-tile `out_w*` and `row1_g{192,256,384}` on native `nb=22` row-major layout (29.24..30.77 vs 28.17 at g=240). Cause: row-major 16-lane-per-block layout stalls at ~75.7% of 862 GB/s on `nb=22` (vs 90% = 23.81 us for 1-row-per-lane `q8s l16` in `round_a`). Needs structural layout/kernel change (e.g. `q8s` or contiguous multi-row loads) for Cycle 2.

## Neon Round 1, Cycle 2 — CPU & Gate PASS, awaiting card clearance (01:42, commit 46b9a6c9)
- **Step 1-2 MEASURE/RANK (`synth/work/cards/step10.log`, `ffn+dense+screen+site4+early+q480+engram`, pos=0..65, VRAM code+args)**:
  - Attention matrices = `3617–3634 us` (target `2123 us` with balanced split; `kWhole` floor `2226.5 us` @ 881 GB/s / `2275.6 us` @ 862 GB/s): `q_a+kv_a+gate` 1252.3 + `index_k` 59.7 (floor 630.2), `q_b` 410.8 (floor 250.4), `k_b` 544.5 (floor 93.9), `values` 362.0 (floor 125.2), `out` 1000.9 (floor 751.2).
  - Engram + dense = `210–214 us` (target `95 us`): `engram_kv` 149.4 (4 layers, `kWhole` floor 113.8, `kSplitEngram` floor 37.9), `dense_gate` 21.40 + `dense_up` 21.54 + `dense_down` 22.16 = 65.1 (floor 51.2).
- **PROVE (`proofs/hy41-q8-attn-c2`)**: `iron-rule prove` PASS (`2824.12 -> 2347.8 us`, `-476.32 us/step` forecast, exit 0); `card_gate.py` PASS (476 us claimed); `merge_gate.py` PASS on `46b9a6c9`.
- **CPU MEASURED (`work/cpu_attn_c2.log`)**: 24/24 guarded real-weight (`VERIFIED-PART1` layers 1 & 30 incl. real `blk.1.engram_kv.weight` with 440 real FP16 subnormal scales) checks PASS across all 12 new kernels in `ops/kernels/vj_hy41_q8_b32.hip` + `short_e4/e8`: `relL2 <= 1.45e-7` vs double, `out_2p_{16,24}` BIT-EXACT vs `nb24`, `short_e4/e8` BIT-EXACT vs `nb8`.
- **STRICT GATE (`hs/b32/b32.hsaco`)**: ALL 12 kernels PASS: `out_2p_{16,24}` 34 VGPR (6-wave), 10 `b32` 1-block-per-lane kernels 47–48 VGPR (5-wave), 0 spills, 0 scratch, 0 flat, 0 `v_fma_mix`, text 932–1580 B.
- **DRY RUN (`attn_c2.sh --cpu`)**: `C2_PROBE PASS` across all 7 head-to-head suites (`out_win`, `out_spr`, `in_win`, `in_spr`, `val_win`, `val_spr`, `engram_kv`, `kBatch=64`, native `b32` + `out_2p` + `short_e4/e8` + tiled `q8s`).
- **CARD RUN HELD (`HUNG CARD`)**: `CARDS_DOWN` active since `01:38:50` (`flow/roles2`); coordinator `01:41` instructed commit + notes + no card jobs before reboot. Ready to submit `attn_c2` immediately once cards return.

## Neon Round 2, Cycles 2 & 3 — MEASURED on card 0 (`01:59`, commits `46b9a6c9` + `02a9d801`, `cards/attn_c2_c3.log`)
- **WHOLE-STEP CONFIRMATION (`synth/work/cards/step11b.log`, `01:54`)**: Cycle 1 bit-exact suite (`+q8exact`) MEASURED **11518 -> 11154 us** short (`89.7 tok/s`, **-364 us** vs **-365.4 us** forecast!) and **41589 -> 41261 us** from 1000 (**-328 us**), **132/132 full logits byte-identical**. `attention matrices` dropped `3668 -> 3318 us` (`3075` + `243` bucketed in `rest`). `core/work/cards/first10.log` (`01:59`) ran real weights with `q8attn` at **10296 us = 97.1 tok/s** (`en==en2`, `tool==tool2`).
- **Cycle 3 CPU & Strict Gate (`02a9d801`)**: Built `ops/kernels/vj_hy41_q8s_attn.hip` (19 kernels, all args `<= 96 B` fitting `Launch::ka[256]`) -> `$D/hs/q8s_attn/q8s_attn.hsaco`. Replaced `fmaf(d, half(s), v)` in `vj_hy41_q8s_loop.hiph` with explicit `v_cvt_f32_f16` + `v_fma_f32` -> **`FMA_MIX_COUNT=0`** (eliminated 154 `v_fma_mix_f32`, 100% FP16 subnormal safe!). Strict gate PASS all 19 kernels: 17 stream kernels `10..44` VGPR (5-10 waves/SIMD), 2 tiled (`kb_flat`, `f8x3`) `56` VGPR, **0 spills, 0 scratch, 0 flat, 0 `v_fma_mix`**. CPU proof `work/cpu_q8s_stream.log`: **39/39 guarded real-weight (`VERIFIED-PART1` layers 0, 1, 30 incl. real subnormals) checks PASS**, `relL2 <= 1.89e-7` vs double, byte-exact GPU repacker parity vs host `q8s_pack` / `q8s_pack_native` / `q8s_pack_native_swiglu`, 2x back-to-back split self-clean verified.
- **CARD MEASURED (`work/cards/attn_c2_c3.log`, card 0, `rc=0`, 6s card time, `kBatch=64`, VRAM code + VRAM kernarg, host allocation-span check, 1/16 FP16 subnormal scales, worst `relL2 = 2.10e-7` vs double, `GPU_REPACK byte_exact PASS`!)**:
  - **Cycle 2 (`C2_PROBE PASS`)**:
    - `out_win`: `row1_g120` 26.92, `row1_g240` 26.99, `out_2p_16` 27.47 (EXACT), `out_2p_24` 30.86 (EXACT), `out_b32_w16/24` 28.16/29.25, **`q8s_l16` 24.08 us (88.6% of 862!)**.
    - `out_spr`: `row1_g240` 14.75, `out_b32_s16/32` 16.59/16.75, **`q8s_l8` 13.31 us (80.1%)**.
    - `in_win`: `nb12_g180` 31.00, `attn_in_16` 31.79, `in_b32_16/32` 35.77/32.94, **`q8s_m8` 30.03 us (91.2%)**.
    - `in_spr`: `attn_in_16` **20.23 us (85.0%, EXACT)**, `nb12_g180` 22.33, `in_b32_16/32` 23.42/22.80, `q8s_m8` 20.99.
    - `val_win/spr`: `values_plain` 9.90/6.17, **`v_fast_32` 6.29**/4.89, `v_b32_32/64` 8.14/8.30 & 6.04/5.99, **`q8s_f4x2_dot` 6.31/4.38**.
    - `engram_kv` (`15360x1536`): `nb8_g240` 34.55, `nb8_g480` 33.67, `short_e4` 33.67, **`short_e8` 32.67 us (89.0%, BIT-EXACT!)**, `eng_b32_32/64` 35.89/33.68, **`q8s_l8` 31.25 us (93.1%)**.
  - **Cycle 3 (`Q8S_STREAM_PROBE PASS`, compact `<=96 B` args, 0 `v_fma_mix`, 0 extra VRAM)**:
    - `A_win`: `nb12_g180` 30.73 -> **`q8s_in4` 29.29 us (93.5% of 862!)** (`q8s_in8` 29.38; beats old 288B `q8s_m8` 30.03 by 0.74 us!).
    - `A_spr`: `attn_in_16` 20.24 -> **`q8s_in4` 19.91 us (86.4%)** (`q8s_in8` 20.40; beats old `q8s_m8` 20.99 by 1.08 us!).
    - `Bq_win/spr`: `short_q4` 9.40/6.04 vs **`q8s_one_f8x2` 9.28/6.09** (tied; `f4x2_s2` 10.11/6.76, `f2x2_s4` 10.06/6.89 SLOWER).
    - `Bk_win/spr` (+RoPE): `absorb_plain` 13.28/12.18 -> `ks16_64/32` 5.69/4.23 -> **`q8s_kb_loop` (41 VGPR 5-wave!) 5.45/4.20 us** (beats `kb_flat` 56 VGPR 5.95/4.51!).
    - `Val_win/spr` (*sigmoid): `values_plain` 9.78/6.02 -> **`v_fast_32` 6.24**/4.83 -> **`q8s_val` 6.35/4.43 us** (`val_s2` 7.09/5.11 SLOWER).
    - `Out_win/spr`: `row1_g240` 27.06/14.46 -> **`q8s_one_l16` 24.51 / `q8s_one_l8` 13.22 us** (`q8s_l16` 24.08; splits `l8_s2` 25.42, `l4_s3` 25.91/14.30, `l4_s5` 25.25/13.95 SLOWER).
    - `Eng_whole` (`15360x1536`): `nb8_g240` 34.33 -> **`q8s_one_l8` 31.14 us (93.4%)** (`f8x3` 31.22).
    - `Eng_split` (`kSplitEngram` `5120x1536`): `nb8_g240` 13.42 -> **`q8s_one_l8` 12.22 us (79.3%)** (`f4x2_s3` 12.26, `f8x3` 12.43).
    - `Dense0_gu` (`4608x3072` fused SwiGLU): **`q8s_swiglu_l4` 37.36 us (93.4%, -7.5 us & -2 launches vs step11b 45.02 us!)**.
    - `Dense0_dn` (`3072x4608`): `nb24_g240` 23.03 -> **`q8s_one_l4_s3` 20.00 us (87.2%, exact 6 recs/wave!)** (`l8` 20.44, `l16` 20.53).
  - **42L `kWhole` attention matrices summary (in probe)**: Cycle 1 native fast **2971.5 us** -> Cycle 3 `q8s` stream **2820.8 us** (`-150.7 us` over C1 native fast, **`-497 us`** over `step11b` `+q8exact`, **`-847 us`** over `step10`!). Forecast (`2831.42 us` incl. `engram_kv` vs measured `2820.8 + 124.6 = 2945.4 us`) was 114 us optimistic because K-split on `out`/`q_b`/`val` lost instead of gaining.
  - **Engram + Layer-0 dense summary**: `kWhole` `181.9 us` (down from 214 us); **`kSplitEngram` + `q8s` `106.2 us`** (`eng=48.9 + gu=37.4 + dn=20.0`, within 11 us of 95 us target!).
- **DEAD ENDS (REFUTED in `attn_c2_c3.log`)**:
  - **DEAD**: Native 1-block-per-lane `b32` (`out_b32_*`, `in_b32_*`, `v_b32_*`, `eng_b32_*`): 1.2 to 4.8 us SLOWER than native `row1`/`v_fast`/`short_e8`. Cause: 32-byte per-lane stride across two 16B loads breaks unit-stride coalescing (2x cache-line transactions) and lacks AHEAD=1 double buffering.
  - **DEAD**: Bit-exact 2-pass `out_2p_{16,24}` (27.47/30.86 vs `row1` 26.92 us). Cause: 2 passes double address setup and LDS barriers.
  - **DEAD**: Wait-free K-split `q8s` on `out` (`l8_s2`, `l4_s3`, `l4_s5`), `q_b` (`f4x2_s2`, `f2x2_s4`), and `values` (`val_s2`): +0.7 to +1.4 us SLOWER than unsplit `q8s`. Cause: global `tmp` write + atomic fence + readback overhead (~0.8..1.2 us) exceeds the CU-fill gain on <=18 MB shapes. (Only exception: `Dense0_dn` `3072x4608` where `l4_s3` exact 6 recs/wave won 20.00 vs 20.44 us.)
  - **DEAD**: `q8s_kb_flat` (56 VGPR 4-wave, 5.95/4.51 us) vs `q8s_kb_loop` (41 VGPR 5-wave, **5.45/4.20 us**). 5-wave occupancy beats 3-record flat loads on `k_b`.

## 05:05 card `substage1` — sub-tile Stage A MEASURED, fused QN/Engram refuted (`work/cards/substage1.log`, card 2, rc 0, 10 s)
- **MEASURED (alternating kBatch=64, card 2, module `hs/sub/vj_hy41_q8s_sub.hsaco` sha c160c387...)**:
  - `in_win`: `in4_base` 11.17 us (54.3% of 862 GB/s) -> `in_sub8` **9.05 us** (67.0%), **-2.12 us/layer**, relL2 1.38e-7 vs double.
  - `in_spr`: `in4_base` 11.46 us (57.1%) -> `in_sub8` **9.58 us** (68.3%), **-1.89 us/layer**, relL2 1.38e-7.
  - Whole-step DERIVED from paired card deltas: 30*2.12 + 12*1.89 = **-86.3 us/step** (forecast 133.9 was 36% high; sim predicted 3.30/2.91, card 2.12/1.89; add ~10% sim rule does not transfer differences: sim base 12.33 vs card 11.17, sim sub8 9.03 vs card 9.05).
  - CPU proof `work/cpu_sub.log`: 4/4 real-weight guarded cases bit-exact vs `vj_hy41_q8s_in8` (nseg 2/3/4), relL2 <=1e-6; `hy41_fp_check` PASS (same rounding-instruction set and mode as in8).
- **REFUTED variants (sim, `work/sub_sim_final.log` and earlier `sub_sim*.log`)**: 32-row `sub4` 12.24 vs in4 12.33 (no gain: only 4 waves/CU); `sub16` 9.35/9.67 vs sub8 9.05/9.48 (slower, 16 waves); K-split2 (`split2_w4/w8`) 9.47/9.23 win, 9.88/9.68 spr (tie/slower than sub8; needs scratch); K-split6/12 one-wave blocks (`splitk6/12`) 9.28/9.04 win, 9.56/9.59 spr (at best tie, scratch+atomics); 4KB-channel staggered wave->part (`sub8s`) 9.00/9.50 vs sub8 9.03/9.48 (no change in sim; channel model absent); out `one_sub4/8/16` 23.56/23.24/25.38 win vs l16 23.47 and 13.23/13.17/15.19 spr vs l8 13.07 (only +0.23 win, -0.10 spr; not promoted); out `one_split2_w4/w8` 18.41/18.43 avg vs sub8 18.20 (no gain).
- **MEASURED fuse probe in same job (refutes `hy41-q8-fuse-norm`)**:
  - `QN_qb_win`: qnorm+short_q4 12.74 -> fused_qnorm_q4 14.62 (+1.88 slower), qnorm+q8s_f8x2 12.60 -> fused_q8s_qnorm_qb 13.38 (+0.78 slower); `QN_qb_spr`: 9.31 -> 10.59/9.85 (slower).
  - `Eng_whole`: erows+nb8 39.88 -> fused_erows_e8 56.89 (+17.0 slower), erows+q8s_l8 35.01 -> fused_q8s_erows 47.85 (+12.8); `Eng_split` 18.35/16.38 -> 23.11/22.55 (slower).
  - `Dense0_gu`: 3launch 44.03 -> fused_d0_gu_exact 36.79 (-7.24 us once, 1 layer), fused_q8s_swiglu 37.32 (-6.71); `Out_win` 24.15 -> q8s_out_fast 23.97 (-0.18/layer x30=5.4), `Out_spr` 13.02 ->12.92 (-0.10 x12=1.2). Only these tiny wins remain; old fuse proof's 340 us/step is refuted, do not use it.
- **Rule correction**: probe savings on a small kernel are not transferable to real step by fraction of floor; card measured deltas are the forecast basis (in4 11.17/11.46 -> sub8 9.05/9.58 = -86.3 us/step). The proof forecast 322.24 should be read as 369.9 us total; TARGETS/gaps update by synth whole step.

## 06:10 index_merge kernel (q8, assigned 05:08)
- Old kernel in sim `q8/work/merge_sim*.log`: random 24.3 us, all_equal 1008.9 us (O(n^2) tie loop), later card `merge1`: old 27.03 / 1091.31 / 879.18 (tie_blocks).
- First new bitwise-selection kernel: sim random27.6, all_equal38.2; found `clamp` sim bug (old/new status102 under sim, CPU emu passed); new kernel avoided clamp; radix8 4pass gave sim 16.0 random/12.1 all_equal but card tie_blocks22.4 >20 target.
- 3-pass 11/11/10 score radix: sim random15.35, all_equal12.01, tie_blocks21.19. Fast 64-candidate pool rank gave no gain and emitted ds_add_rtn_u32 unknown to sim -> dropped.
- Final: exact-score shortcut after pass0 (min in chosen 11-bit bucket + count, skip remaining 2 passes if one exact score): sim random16.26, all_equal12.09, tie_blocks16.12; CPU 64/64 PASS; strict gate 52 VGPR/81 SGPR/0 spills/LDS22564/TEXT15096; card merge1 verified old vs intermediate bit-identical 39/39 and random15.97/all_equal13.70. Final card merge2 blocked by GPUQ safety-latch HOLD at 06:10.

## Round 10 CPU steps (06:22-06:25, no card: GPUQ safety-latch HOLD)
- New helper `core/hy41_merge_step.hpp` (commit 305965f3): `merge_fast_patch(vector<Launch>)` and `merge_fast_patch_placed(vector<Placed>)`; validates old merge shape (gx=1, gy=1, block=256, bytes=64) before mutating, returns false atomically on malformed launch, ignores lists with no merge launch (short context). CPU test `tests/test_hy41_merge_step_cpu.cpp` log `merge_step_cpu.log`: `MERGE_STEP_PATCH PASS (direct+placed, atomic on malformed, idempotent)`.
- CPU proof extended (commit 2f6bd80b) with probe's fewer-than-511-valid shapes: own=262143 valid 411 random and 400 all-equal; `merge_cpu.log` now `ALL 66 MERGE_FAST CPU CHECKS PASS` (0 FAIL). Proof `proofs/hy41-q8-index-merge` still card_gate PASS 8444 us.
- Final kernel unchanged from 9ee0823d: sim random 16.26 / all-equal 12.09 / tie_blocks 16.12 us; intermediate card merge1 bit-identical 39/39, random 15.97 / all-equal 13.70 / tie_blocks 22.39 us. Final card merge2 cannot queue while GPUQ HOLD (`hold_diagnose --release` refused again at 06:24: systemctl is-active timeout, safety monitor did not write this hold; owner/coordinator must clear). Core handoff includes helper path; long-context whole step pending core.

## Round 11 (06:25, CPU only; GPUQ HOLD persists)
- Integration helper CPU test compiled against real core Launch type (`core/hy41_step.hpp`, commit 05ba1a02): `MERGE_STEP_PATCH PASS (direct+placed, atomic on malformed, idempotent)`. Kernel unchanged (9ee0823d); card merge2 still blocked by HOLD; no card job submitted.
- Round 11 CPU value proof of the actual built .hsaco: simulator executed all 39 case-cards of `merge_probe` (`MERGE_ONLY_NEW=1 MERGE_REF_CHECK=1`, `--exec 1000`, log `merge_ref_sim.log`) and matched the host reference bit-for-bit (`MERGE_REF_ONLY PASS`). This checks the non-EMU card code path (DPP reductions, 11-bit radix, exact-score shortcut). GPUQ HOLD still blocks card merge2.

## Round 12 CPU (06:27): step helper + kernel emulated end-to-end
- `tests/test_hy41_merge_cpu.cpp` adds `run_step_patch_check`: uses real `core/hy41_step.hpp` Launch and `core/hy41_merge_step.hpp`; patched launch keeps geometry/ka/layer/what, only kernel name changes; other launches untouched; malformed old launch returns false atomically; emulator executing the patched `ka` matches `ref_merge` status/flag/sel. Log `merge_cpu.log`: `merge_fast step patch+emu PASS`, `ALL 67 MERGE_FAST CPU CHECKS PASS`. GPUQ HOLD continues; no card merge2.

## Round 13 CPU (06:28): 42-layer helper test + jitter baseline
- `merge_step_cpu.log`: `MERGE_STEP_42 PASS` (12 sparse-layer merge launches in 42-layer list, direct+placed, malformed atomic). Proof adds measured core longfasttrace1 jitter baseline 604 us/step -> DERIVED new 195 us/step saving ~409 us/step; repeated-tie baseline 8660 -> 8444 us claim. GPUQ HOLD continues.

## Round 14 (06:29): CPU analysis file
- `proofs/hy41-q8-index-merge/CPU_ANALYSIS.md` committed: documents old kernel's per-entry series and new kernel structure; no code/speed change. GPUQ HOLD still blocks merge2.

## Round 15 (06:31): prefix-scan alternative REFUTED in simulator
- Replaced 8-step Hillis-Steele `scan256` with 16x16 two-level scan (3 barriers, shared ps/pc, unroll1): strict gate PASS 47 VGPR/67 SGPR/0 spills; CPU 67/67 PASS; simulator random 16.26->22.50 us, all_equal 12.09->17.17, tie_blocks 16.12->22.38. Cause: 16-iteration serial shared-load loops dominate despite -6 barriers/scan. Reverted to 9ee0823d kernel, hsaco sha 0522aabe; recorded in `proofs/hy41-q8-index-merge/ALTERNATIVES.md`. GPUQ HOLD continues.

## Round 16 (06:33): fuzz CPU proof
- 24 deterministic random cases (random mode/own/valid counts 1..511 per card, distinct pools) added to `merge_cpu.log`: `ALL 91 MERGE_FAST CPU CHECKS PASS`, ~2 s. No kernel change; GPUQ HOLD continues.

## Round 17 (06:34): sanitizer CPU check
- ASan+UBSan build of `test_hy41_merge_cpu.cpp` under light.sh: `ALL 91 MERGE_FAST CPU CHECKS PASS`, 0 findings (`merge_cpu_san.log`). No kernel change; GPUQ HOLD continues.

## Round 18 (06:35, still hold-blocked)
- No card run possible; GPUQ safety-latch HOLD persists (core 06:30: recover refused-unknown, hold_diagnose refused "[quote removed]"; guards active but owner/coordinator decision needed). Updated proof with exact ready `merge2` command; `work/STATUS` BLOCKED on hold + core long-context whole step. Kernel/CPU checks unchanged (91/91, sanitizer PASS, hsaco sim 39/39).

## Round 19 (06:37): core integration reviewed
- Core commit 7e9db6cf integrated exact kernel (file sha 12df30c6, hsaco 0522aabe) + helper in StepBuilder/bounds/guard/gate; core merge_fast_integration_cpu.log PASS 67 checks, 14796 stripe_fused launches, 18774 check-only 0 refusals. Added to q8 proof (commit documentation). GPUQ HOLD still blocks card accuracy/merge runs.
