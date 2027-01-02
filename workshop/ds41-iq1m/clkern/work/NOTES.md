# UPDATE 100 — FINAL HANDOVER to dsdense, 00:30

Lane stopped. **No waiting jobs, no active services, no engine changes to merge.** Do not run any old command below. You own exact M1 and M6. M1 exclusive dense 4.679/4.767 ms @16/1200 vs 2.0 ms; rank0 trunk read floor 2.287 ms. Do not book standalone byte savings as critical-path wins.

- `a714ee9d` on iq1m/clkern: standalone `proofs/dense-m1-mixpair/` offline complete, NOT measured. No new layout. Combine 60 independent state_mix_m1 groups (guard fifth wave but keep all barriers) with 120 dense groups twice: QA/KV and shared GU on rank0. DERIVED 80 launches removed = 376 us/step, history ~330. Conflicts with any other owner of these two mixes: check dsmoe/flow first. No additional overlap credit. `csa/work/cards/csa-overlap-v1.log` rules out relying on no-barrier alone.
- Real layers 0/7/21, CPU SIMT mix 256 vs 320 reversed twice bitwise, dense products vs GGML relL2 ≤1.38e-7. Strict, preflight, five compiler contracts PASS. 51 VGPR, 4232 LDS, 15 waves/CU cap (not sampled). Exact next offline command: `cd /srv/dev/projects/ds41-iq1m/clkern/work && ./pair/probe --dry "$PWD/pair/in.bin" "$PWD/pair/mod"`. Missing fixture: `./pair/cpu /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of*.gguf pair/in.bin` (fixture exists; do not overwrite). `pair/src` = isolated archive of 5de530b8 with make.py applied, `pair/buildmod.py` scans probe.cpp, `pair/gate.py` pins contracts.
- If still appropriate, cherry-pick a714ee9d into dsdense and check proof and CPU receipt under your lane, refresh gates/preflight, read queue descriptions. Only then from dsdense/work with `P=/srv/dev/projects/ds41-iq1m/clkern/work/pair` use `VJ_LANE=dsdense ../../card.sh -p dense-m1-mixpair -d "Decides whether combining two independent state updates with the dense projections saves two launches with identical results." -t 45 mixpair1 -- "$P/probe" --gpu "$P/in.bin" "$P/mod"`. Drop if any bit differs or <9.4 us/layer; no whole-step claim without clmega. No card submitted by clkern per UPDATE 100.
- Dead ends: planes1 78.932→84.569 us for four products, bitwise, loop 75→86 vector instructions. Drop loader permutation; sent forecast error to clmri. O_A+O_B alone <0.2 ms; occupancy probes cancelled permanently. No change of numerics.

# clkern NOTES (historical)
## Working table (MEASURED probes, DERIVED floors at 842 GB/s), per layer rank 0
one row: dense 127 us (floor 57), csa 32-70, GU Q1_0 28.6 warm/32.9 cold (7.9), GU IQ1_S 40 (10.5), Down IQ1_S 34 (5.3)
six rows (22 experts, 36 slots): dense 252-270 (57), csa 97-108, GU Q1_0 94 (29), GU IQ1_S 228, hybrid 213 (38), Down IQ1_S 146 (19)
Largest excess per step: six rows dense 7.8 ms, Down 3.3+2.0, GU IQ1_S 2.6, GU Q1_0 1.6; one row dense 2.8 ms, csa 1.3, Down 0.75, GU 0.6+0.4.

# Kernel table from the real step (2026-12-24 22:55)
Position 16, card 0, trace clstep/work/tl16a.arm0.tsv (base plus packet lists); experts counted as 22 distinct for six rows, 6 for one. Tool: kt2.py TRACE ROWS.
| family | rows | us/step MEASURED | MB read DERIVED | GB/s | floor us at 842 GB/s | excess us |
|---|---|---|---|---|---|---|
| dense Q5_K q_b+o_a+o_b+shared Down (40 layers) | 6 | 7983 | 1318 | 165 | 1565 | 6418 |
| Down IQ1_S (26) | 6 | 3690 | 419 | 114 | 498 | 3192 |
| gate/up IQ1_S (14) | 6 | 3200 | 454 | 142 | 540 | 2660 |
| sparse attention (40) | 6 | 2306 | 28 | 12 | 33 | 2273 |
| Down IQ1_M+IQ2_XS+Q1_0+IQ2_XXS (14) | 6 | 2403 | 252 | 105 | 299 | 2104 |
| gate/up Q1_0 (24) | 6 | 2765 | 581 | 210 | 690 | 2075 |
| shared gate/up Q5_K (40) | 6 | 1643 | 216 | 131 | 257 | 1386 |
| q_a/kv Q8_0 (40) | 6 | 1518 | 388 | 256 | 461 | 1057 |
| output head + 2 hash projections | 6 | 789 | 236 | 299 | 280 | 509 |
| gate/up IQ2_XS (2) | 6 | 524 | 100 | 190 | 118 | 406 |
| dense Q5_K q_b+o_a+o_b+shared Down (40 layers) | 1 | 3126 | 1318 | 422 | 1565 | 1561 |
| Down IQ1_S (26) | 1 | 933 | 114 | 123 | 136 | 797 |
| gate/up IQ1_S (14) | 1 | 887 | 124 | 140 | 147 | 740 |
| sparse attention (40) | 1 | 645 | 28 | 43 | 33 | 612 |
| gate/up Q1_0 (24) | 1 | 714 | 158 | 222 | 188 | 526 |
| Down IQ1_M+IQ2_XS+Q1_0+IQ2_XXS (14) | 1 | 566 | 69 | 121 | 81 | 485 |
| shared gate/up Q5_K (40) | 1 | 666 | 216 | 324 | 257 | 409 |
| output head + 2 hash projections | 1 | 643 | 236 | 367 | 280 | 363 |
| q_a/kv Q8_0 (40) | 1 | 666 | 388 | 583 | 461 | 205 |
| gate/up IQ2_XS (2) | 1 | 135 | 27 | 201 | 32 | 103 |

Findings
- Six-row Q5_K (diag1.log, chain of six shapes 251 us): no weight reads -8, no barriers -9, no activation loads -33, no LDS reads -55. Loop time = ALU cycles + LDS cycles (UPDATE 50 costs), they do not overlap.
- 512-lane groups: refuted (wide1.log). Three-token stationary kernel (row3/, activations in registers): 620 against 632 modelled cycles because weights are decoded twice; not run, not worth it.
- Digits (BFP24, three v_dot4 per 4 weights) for dense: worth it only with 32 weights of ONE sub-block per lane: about 330 against 632 cycles per 32 weights x 6 rows, about -90 us per layer = 3.6 ms per six-row step (ESTIMATE). Changes rounding (about 1e-7): the user decides.
- Group counts that are no multiple of 60: o_a, shared gate/up 3.2 groups per CU, o_b, shared Down 5.33. Fix = switch "even".
- Head: logits were fetched card after card (1.5 ms at six rows); fixed, see proofs/head-parallel-row1.

# State 2026-12-24 22:56
- Branch iq1m/clkern 79836de2 = clmega 2ab98f88 + switch "even" (bit 22). Merge gate PASS, 5559 shapes PASS on the CPU, no card result yet. Build: work/step/k4.
- Four rows per activation read ("r4"): kernels in work/wide/r4.hip (generator mk_r4.py), objects r4q.hsaco; engine wiring parked in work/wide/even_plus_r4.patch (made before the Q8_0 kernel went into r4.hip's wiring was tested; never built, never run). Proof src/proofs/dense-m6-r4 written before the run: 28.4 us per layer, 1.14 ms per six-row step (DERIVED).
- r4 obstacle: 98 / 93 VGPR against the class limit 64 in hsaco_gates.txt. Needs a decision of the gate owner (LDS already limits a CU to two groups, so the wave count does not fall). Do not raise the limit or add a waiver on your own.
- Card run r4b measured nothing: the probe loaded its modules by a name with the "+bal" suffix (my bug, fixed). Same arms rerun as r4c: c0 = shipped, c1 +bal = even, r4q +r4 = four rows; bits compared with arm 1. Probe: probe_b5.cpp.
- Never ran: bal1, bal2, r4a (cancelled by me while waiting, replaced by r4b), ab2-k1-p16 (contained in mega2), ab4-k3-*.

# FINAL STATE 2026-12-24 23:12 (replaces the 22:56 state above)
- Branch iq1m/clkern 206f508a: engine code identical to clmega 2ab98f88 plus the earlier merges; adds only proof records. Switch bit 22 "even" no longer exists.
- Refuted on the card: 512-lane groups, multiples of 60 groups, four rows per activation read. Dropped on paper: three-token stationary kernel.
- WARNING: "loop time = ALU + LDS cycles" fitted the shipped kernel but failed for kernels with other wave counts. Every price made with it is unproven: BFP24 digits (3.6 ms per six-row step) and row3. Re-model with waves per SIMD before building. Untested guess: with two groups per CU only two waves per SIMD hide latency.
- Next step: one-card diagnosis varying waves per CU at a fixed kernel (smaller LDS per group: stage 2 blocks, not 4), then price again.
- Open, not mine to run: mega3-p16 / mega3-p1200 (clmega) = 41-repetition comparison of the in-place layout and exact check at 1200. Six-thread logit copy (7bf8bc88) has no separate measurement yet.
- Lanes: csa has union cache, index scorer and N=5/10/15 planes waiting for whole-step runs; experts Q1_0 sum tables; xdown lossy dot4, default OFF, user decides. attn is paused.
- Largest gaps at six rows (table above): dense Q5_K 6.4 ms, Down IQ1_S 3.2, gate/up IQ1_S 2.7, attention 2.3. clunlock's sum tables aim at the routed experts.

## M1 takeover 2026-12-25 (UPDATE 93 replaces six-row work)
- `c008b367` diagnostic only. M1 O_A production ELF `step/k4/mod/vj_ds41_iq1m_dense_row1.hsaco` pinned in `src/proofs/dense-row1-occupancy/PROOF.md`. `m1/gate.py` regenerates the four compiler contracts/reports from work. Real weight fixture `m1/fixture` + `m1/oa.bin`, probe `m1/waves`. Queued once 23:54 as `clkern-m1-oa-waves.service` via card.sh, before UPDATE 97. Read `cards/oa-waves1.log` and journal before doing anything else; no second submission. No measured gain claimed.
- `kt2.py` repaired: ignore untimed BARRIERs and use M begin width, not csa_m6_union as a width marker. MEASURED rank0 median busy us/40, 8 trace samples, tl16a / tl1200_cv0: qb 1040/1048, ob 985/977, oa 726/737, shared down 374/378, GU 666/686, qa+kv 666/767. Not additive critical path. Rank1 qb/ob/oa at 16: 784/765/558. Rank2: 1023/942/731.
- 2 ms serial dense target below read floor (DESIGN.md). dsdense owns M6; it already measured the M6 occupancy test, does not own streaming tiles. Four-block streaming-only proposal HYPOTHESIS, not permission to build. Keep M6 layout compatible. UPDATE 97 now requires card.sh -p and cpu_check for speed, -m for no-claim diagnostics, plus current obj/hsaco_gate.*o. Combined tests via clmega.
- 00:18: oa-waves1 CANCELLED before grant, no measurement. card.sh explain recorded. Asked main about simultaneous cancellations. Replacement `m1/waves2` from 04bd7e8c, exact dry check and negative passed, preflight/gates PASS. HIP direct, no engine helper. After coordinator clearance use `VJ_LANE=clkern ../../card.sh -m "[quote removed]" -d "[quote removed]" -t 45 oa-waves2 -- "$PWD/m1/waves2" "[quote removed]" "$PWD/m1/oa.bin"` as user service after checking news and queue. UPDATE 98 skill read. stream4 history credit zero; not authorized. No engine change.

## 00:23 FINAL supersedes earlier queue instructions
- UPDATE 99 cancels both occupancy-only jobs permanently. No outstanding services. No resubmission. Individual speed runs need committed -p proof and CPU check; no -m trace. Read final INBOX.
- 7d2c6c89: one structural design and one run as requested. Standalone patch under src/proofs/dense-q5-waveplanes, scratch mirror m1/src, no engine edits. Real L0 CPU check m1/planes-cpu.log, dry + negative PASS. Eight compiler gates m1/planes_gate.py. cards/planes1.log REFUTED (see TRIALS). Corrected model in PROOF.md; no second probe. Sent dsdense and clmri.
- Three screened misses: O_A→O_B single resident barrier saves at most 130 us before occupancy costs; three-matrix stream4 sensitivity HYPOTHESIS zero gate credit; four-matrix waveplanes slower. No credible positive byte-only forecast. Next structural direction: shared expert work overlapping routing, conditional on independent queue evidence from csa; do not duplicate its test. Rank0 GU+Down 1.04 ms busy at 16, only GU ~0.666 ms directly credited. Check scratch lifetime and router publish dependencies before pricing.
