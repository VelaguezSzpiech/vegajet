| trial | commit/object | variant | measured wo_a us/layer (same card, 150 ms rests) | verdict |
|---|---|---|---|---|
| probe1 | 1f5dd617 / 9cad10ce | staged LDS 12800B/chunk, fence kept | old 93.60 -> 76.16 (-17.44) | KEEP (merged) |
| probe2c | 1f5dd617 / 7bd6779b | vA no inner fence | old93.12, vA76.48 | neutral vs 76.16 |
| probe2c | 1f5dd617 / 04752a5c | vStage compile-time staging | 76.32 | neutral/refuted |
| probe2c | 1f5dd617 / 744c4ad3 | vFull2 full 25.6KB LDS, 2 batch | 167.20 | REFUTED occupancy2 |
| probe2c | 1f5dd617 / cbe4d409 | vFull4 full LDS, 4 batch | 278.72 | REFUTED |
| probe3 | 1f5dd617 / 660dd... | vPairLoopS row-pair + switch | old94.88, vA76.48, pair79.68 | REFUTED |
| probe4 | uncommitted source / 9708774f | vSpec5 query==5 branch-free fast path, LB5 | old92.48, vA76.80, vSpec5 70.40 (-22.08) | KEEP |
| stride1 | 9708774f | nb128..144 weight row stride | 70.24 (128), 74.56 (144); padding no gain | dead end |
| tile-noFence | vTile_noLoad | token fence removed in tile | wq_b 79.68 -> 80.16 | REFUTED |
| tile-persist | vTileP5 (42/100/9600, 0 spill) | persistent tiles grid4096/2048/1024/512/256 | 80.32/78.40/78.24/78.88/89.28 | REFUTED (<2us) |
| tile512 | vTile512 (40/82, LB512,3) | block512 16 rows/WG grid rows/16 | wq_b 79.20->80.48; wo_b60.32->60.96 | REFUTED |
| tile-pair | vTilePairB (46/89, LB5) | 2 rows/sub share activation regs, grid rows/16 | wq_b79.20->77.12(-2.08); wo_b60.16->88.32(+28) | REFUTED (wo_b tail) |
| tile-stride | old object shape sweep | wo_b nb256/257/272 stride4096/4112/4352B | 60.00/49.44/47.52 us (+0.4/+6.25% bytes) | channel trap found |
| tile-pad1 | vTilePad | optional DenseArgs.format stride | wo_b stride257 -11.52, 260 -12.80, 264 -13.76 (46.56); wq_b max -0.64 | KEEP wo_b stride264 path |
| woa-pad1 | vWoaPad | optional VjDsparkWoa.reserved stride | wo_a stride129 -2.56,130 -3.20,136 -3.68 (67.04) | KEEP optional (dspark wiring) |
| wqb-s64 | f5f787c3 / 9830605f | s64 nb33..64 block256 | old79.52 ->58.88 (-20.64) parity0 | KEEP |
| wqb-s64b512 | ddb44d41 / aa8bbd30 | s64 block512 16 rows/WG | old79.68 ->51.20 (-28.48) parity0 | KEEP |
| s64b768 | vS64b768 | block768 24 rows | 51.52 (>51251.04) | REFUTED tail/cliff |
| woa-v768 | 19ead91b / 85afb934 | woa block768 12 rows | old70.24 ->61.92 (-8.32) parity0 | KEEP |
| prep-grid | vPrep16/32/64 | prep chunks16/32/64 | 11.52/11.52/13.44/16.48 | REFUTED |
| s64-pad4 | vS64pad4 | LDS pad 13696B cap4 WGs (8/SIMD) | wq_b 79.52 ->55.20 (-24.32), parity0 | REFUTED (+4 vs unpadded51.20) |
| s64-pad3 | vS64pad3 | LDS pad 17792B cap3 WGs (6/SIMD) | 79.84 ->64.00 (-15.84), parity0 | REFUTED (+12.8 vs unpadded) |
| qual6-route | S IQ1_S, 6 domains | survey layer, S302.place | 4258 tokens; code/maths/prose/thinking/German/tool; evicted_ms0; run1 heat stop at82C during German, run2 cooled complete | dataset captured |
| S315_draft | new placement, 2.4GB/card reserve | greedy fit all6; 12,706 experts | outside0.30% vs S302.place 2.09%; hit99.70%; copied4.64 vs32.25 MB/tok | DELIVERED (work/qual6/place) |
| p64-wob | 6892de5d / 603bb1d1 | tile p64 block512 64-blk chunks, stride264 | old v2_b256_pad264 46.08 -> p64_b512_pad264 43.84 (-2.24), parity0, 40V/9600L/4408B | KEEP shipped |
| job1-draft240 | ov_26c75802 | S315_draft240GiB.place + CARD_LIMIT 31.5GiB, run.sh | queued 22:19 (id 1a520279), pending vs cap315-loadb | PENDING |
| job1-s315d240 | ov_26c75802 + S315_draft240GiB + limit31.5 | whole step pos16 reps41 | m=1 15.14 (base 15.18), m=6 39.24 (base 38.56, +0.68), cpu_load 45-51 vs 2.8-3.4; EXACT PASS all m; 12615 experts+2745 cold | MEASURED (reported cldraft) |
| wqb-s64s | CPU object sha 5db0a662 | spread staging 200 threads | 22V/60S/9600L/3980B, CPU parity 8/8 exact | CPU PASS, card probe pending |
| wqb-s64h | CPU object sha 5db0a662 | hoist tail load | 24V/44S/9600L/3648B, CPU parity 8/8 exact | CPU PASS, card probe pending |
| p64-hoist | CPU only | hoist h0+h1 weights | 48 VGPR vs 40 (occupancy 6->5/SIMD) | REFUTED on CPU |
| wqb-s64w | CPU object sha 60fec51d | tail h1 on waves 0,1 via LDS pbuf | 26V/44S/12160L/3924B, CPU parity 12/12 exact; dot8 wave-instr 320->200/WG | CPU PASS, card probe queued (wqb-s64-4a) |
| q5waves-1 | w0/w1280/w3840/w6912 LDS 13312/18432/28672/40960 | Q5_K fixed kernel, 4/3/2/1 WGs/CU | M6 chain 249.0/266.8/293.5/421.1; M2 169.1/179.6/201.2/299.1; bits PASS | MEASURED (model corrected: F=1/1.10/1.24/2.06) |
| wqb-4a | 4 modules same symbol s64, card2 23:57 | base/s64s/s64h/s64w wq_b M=5 | med 50.88 / 51.84(+0.96 refuted) / 47.20(-3.68 KEEP) / 53.12(+2.24 refuted); parity0 | MEASURED, s64h shipped |
| bfp24-1 | r1 old lds layout card0 00:22 | BFP24 Q5_K q_b R=1 vs base c0 | CHECK relL2 2.5e-7; base 52.40 vs 63.56 (+11.16, REFUTED); cause 2-way LDS bank conflict 96B stride, 1 sdot4 chain, scalar loads | MEASURED REFUTED |
| bfp24-v2 | v2c2/v2c4 card ready | conflict-free LDS, 4 chains, vector loads, n_groups, 4 Q5_K shapes | CPU digit relL2 1.4e-7; 52V/0spill/4824L; card_gate PASS expected 307us; queued after hour limit | PROOF PASS, card pending |
| mixpair1 | a7f670fa / probe clkern/work/pair | co-dispatch 60 state_mix_m1 + 120 dense QA/KV and GU | PASS bitwise coefficients/counters; arm0 51.24 vs arm1 40.15 us/layer = -11.09 us/layer (-444 us/step) | MEASURED KEEP, ready clmega |
| spec6-1 | c9cb03b7 (reverted) + object ed68553a | exact M=6 compile-time specialization of dense Q5_K/GU/Q8 (hoist lane const, no pingpong, unconditional loads) | base chain 243.92 -> spec6 242.72 us/layer (-1.20; q5 +0.42/+0.44/+1.44/+0.14 slower, sh_gu -1.44, qa_kv -0.32 faster); exact bitwise PASS, M=5 guard PASS | REFUTED (<10 us/layer; ISA ALU -32/-60/-6 cycles did not transfer; reverting source) |
| mixm6-1 | 01bd40d2 / 066d9725 | M=6 mixpair probe (first run) | INVALID: HIP grid passed workitems instead of blocks -> huge empty block overhead, 953us; not a result | DISCARD (probe bug) |
| mixm6-2 | 01bd40d2 / 066d9725 | M=6 dense mixpair: fold state_mix_m6 into q_b and shared-Down dense_q5k_m6 launches | bitwise dense/coeff PASS, guard PASS, active PASS; base 99.68 -> cand 78.98 us/layer (-20.70 us/layer = -828 us/step; forecast -376); q_b 66.18->55.66, sh_dn 33.58->23.46 | PASS KEEP; ready clmega combined switch mixpair+state mix |
| plain6-sim | abdd1d6f / ebbac842 | M=6 exact compile-time specialization Q5_K/GU/Q8 (unconditional x loads, no M predicates, original FS/LDS schedule; o_b shape-constant symbol) | simulator actual objects: q_b 47.81->45.55, o_b44.90->43.38, sh_dn17.18->16.22, GU31.78->28.37, q8 30.19->28.50 us, all VERIFY diff=0; bitwise simt real O_A PASS; strict+compiler gates PASS | SIMULATED PROVED 209us/step (raw ~444); JOINed clmega combined run; no card probe |
| rowsplit-ob1 | work/realw v14/v23 | one lane/row Q5_K split-K, real o_b rank0, simulator 8a40d2d72d96 | generic 49.13 us; v10 split main 33.51 (old sim), new-sim v14 main+red 33.89+2.66=36.55; half+acc v23 32.64+3.00=35.64 us (-27.5%); relL2 3.095e-7 not bit-equal; 45VGPR/0spill/5 waves | FORECAST ONLY, rounding decision pending |
| rowsplit-oa1 | work/realw v22 | same split for o_a 3x1024x4096 (64-group shape), real rank0 | generic 41.59 us; v15 main+red 32.59+2.53=35.12 (-15.6%); fast v19 31.71+2.53=34.24; half+acc v22 29.52+2.83=32.35 us (-22.2%); relL2 3.331e-7 not bit-equal; 45VGPR/0spill/5 waves | FORECAST ONLY, rounding decision pending |
| lane-layout | commit 522d8100 / lane_final object 64eaef0d | exact in-place lane packing (16x10B 5-bit fields per 176B block) + fma_mix dequant, old tree/FMA order; real weights sim 8a40d2d72d96, same weight address A/B | o_b 49.55->44.70 (-9.8%), o_a 41.24->37.51 (-9.0%), q_b 48.59->45.59 (-6.2%), GU 32.87->29.69 (-9.7%), sh_dn 18.48->18.55 (+0.4%); all rowdiff=0 relL2=0 bitEq=1 PASS; strict+compiler gates VERIFIED_1TO1; proof credit 414 us/step | SIMULATED PROVED |
| lane-m6-1 | d62a0ce3 / 64eaef0d | real MI50 card probe (card 0, 12 alternating pairs, 150ms rest, real weights) of dense-m6-lane | o_b 55.04->49.92 (-5.12), o_a 51.04->46.72 (-4.32), q_b 56.80->52.16 (-4.64), GU 40.32->38.24 (-2.08), sh_dn 24.00->22.88 (-1.12); all bitEq=1 PASS; 4 claimed shapes = -16.16 us/L = **-646.4 us/step** (vs 590.4 raw forecast) | MEASURED PASS KEEP |
| exp6-v8v9 | work/exp6 (sim b7528db12e72) | bit-exact old-tree variants on o_b: v8b hoisted 176B, v8a 2-wave 6KB LDS 176B, v9a/v9c pair-packed+precomputed FP32 scales P320/P256 | v8b 44.67 (neutral vs lane_ob 44.59), v8a 46.83 (2 barriers+extra loads hurt), v9c P256 41.45 / v9a P320 42.21 (local 40% + memory 40-49% caps old 32-lane tree; plus packing bug relL2 1.65); v10 r4 spilled 18-23V | REFUTED (old-tree ceiling ~41us) |
