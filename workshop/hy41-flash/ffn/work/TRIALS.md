# ffn: TRIALS (newest last). EMU = CPU emulator, MEASURED = card
- EMU 22:2x site: test ran the last group twice and applied the update twice (relL2 1e-1). Fault of the test, fixed by emu_site().
- EMU 22:4x IQ4_XS gate/up and down relL2 1.4: pack_exp_unit and kexp's reference both read the nibbles in pairs; ggml has 16 low, then 16 high ones. Fixed (dc764d88).
- 22:5x site on 8 groups: 177 registers with all of hc_fn held while waiting; 96 after folding it with post; 66 with scalar bases; 64 with next_norm in shared memory. Limit 64. hc scale and base read after the meeting would have been a dependent load: now read first.
- 22:5x IQ3_S down: 50 registers with look-ahead 2 (limit 48), spills 8 B when forced to 48, 46 with look-ahead 1: used.
- 23:0x args in one load (kexp): FfnInKA starts with the 200 bytes of a Q8Args.
- 23:0x CPU: router as BF16 (3.15 MB less per layer), out kernel that sends its cells, site with its own part from cells: proven on the emulator (<= 5.1e-7). ffn_flow was killed at 480 MiB (light.sh), needs heavy.sh (about 750 MiB).
- 23:2x CPU: whole step with fusions, 1e-5 limit FAILED (streams 1.1e-5). Cause measured with HY41_FORM: the plain step with its input off by one ulp moves the streams 3.2e-5 (FP16 caches); half alone 2.3e-7, sites alone 1.1e-5. Limit set to 1e-4 with that reason. 3 layers, 4 positions: PASS (worst 4.3e-5). Each launch from equal input stays <= 5.1e-7.
- 23:33 ffn1: no result, "card 2 VRAM not drained" before the start. ffn2 submitted.
- 23:33 synth step2, 6 layers, host arguments, synthetic weights, MEASURED: ffn_in 47.8 us (median), sites 39 to 40, expert gate/up 41.7, down 44.2, ffn_out 14.0. My forecast (in 17 to 34, sites 12) is REFUTED. site_attn of layer 0 has no peers and still takes 35 us, so it is not the wait for the exchange.
  Hypothesis, not measured: probes repeat a launch with warm caches, in the step code (site 7.3 KB, ffn_in 8.2 KB) and data come from card memory. ffn2 has a cold arm that decides it (vj_hy41_cold).
- 23:33 pack_4 MEASURED: IQ4_XS up 22.1 / down 14.1 to 15.3 us, IQ3_S 26.7 / 15.8, but WRONG for activations times 1e-5: down 4.2e-5 and 4.9e-5, gate/up 5.7e-6 (limit 1e-6). Cause: two FP16 parts reach down to 2^-34 only. kexp fixed it in 03967acb (lift by 2^16 for small lanes, covers gate/up too). I had a fix for down only (constant 128, emulator 1.6e-7), dropped for theirs.
- 23:4x Whole model, addresses only: all 41 halves and 84 sites fused with weights as core's loader joins and packs them, order and spans proven, a missing fusion is noticed (ffn_flow plan-ffn).
- 23:4x CPU: IQ4_XS down with look-ahead 2 needs 49 registers with kexp's fix (limit 48), the loader would refuse it. Look-ahead 1 (45 registers), pack_4: 15.3 instead of 14.1 us.
- 23:5x CPU: packed units (kexp) for IQ3_XXS, IQ2_S, IQ2_XXS behind ffn_small_packed: layers 1, 6, 8, 15, 16, two grids, <= 5.2e-7. A first run printed no verdict (kernels missing in the emulator's table); not counted, repeated.
- 23:5x ffn2 MEASURED (card 2, host arguments, warm caches, build without the fix for small activations): PASS, 41 halves with one site each 18402 -> 4684 us. Alone: in 30.6 (F32 router 31.2), out 12.5, out with cells 12.8, site 11.3 (plain 20.5), gate/up 24.9 / 29.7 / 32.2 / 35.1 / 45.1 / 53.1 us (IQ4_XS, IQ3_S, IQ2_XXS, IQ2_S, mixed, IQ3_XXS), down 17.3 / 17.9 / 43.3 us (IQ4_XS, IQ3_S, IQ3_XXS). Balanced: first 8.7, pick 17.5 without exchange, shared 10.1, chain 38.0 us against 30.6 for `in`.
  Learned: BF16 router saves only 0.6 us although it reads 3.15 MB less: `in` waits for the choice, not for bytes (kexp has 21.7 us without the choice). The balanced split is slower on one card as long as pick costs 17.5 us.
- ffn3 submitted 23:56: cold arm, packed units, arguments on the card, fix for small activations.

- 00:03 step3 MEASURED provisional ffn+dense 16.60 ms (60.2 tok/s, 23% ceiling), site 3487 us, in 2039, out 724. 58/66 token mismatches. Rejected initial ungrounded estimates; conditional DERIVED forecasts anchored to measured components now PROVED.

- 00:05 rank8 changes no reduction, compacts keys, adds all 49 possible accepted candidate counts and double normalized weights on normal inputs. Build and CPU verification pending light.sh slots. ffn3 waiting with 16 preceding jobs. No performance conclusion.

- CPU MEASURED 1568 exact compact top16 cases, all n=16..64, keys incl equal -inf, guarded logical slots, no address or order failures. This is a separate arithmetic check, not HIP execution.

- 00:11 CPU MEASURED rank4.log 109 exact and 3 NaN valid-id cases; normalized weights worst 1.34e-7 vs double, layer 30 balanced matches whole bitwise; whole partial 4.2e-7 vs plain. 47/28 VGPR, 4416/4420 LDS, no spills, loader gate PASS. Step history for code residency predicts -0.38ms vs DERIVED -0.588ms.

- 00:13 CPU alternate binary grid PASS, cold parser accepted complete simulated record and rejected three partial logs. IronGate updated to input block only (DERIVED 760.14 us step3); no card measurements yet.

- 00:19 ffn3 FAIL before timing, scalar-only cold_b reports 0 VGPRs, KFD refuses. Reproduced offline after correcting loader_gate.py. Added vector instruction to minimal predecessor. No new GPU timings. CPU MEASURED balanced guarded layer30 F32/BF16: exact against whole partial, max vs plain 4.6e-7. 31 VGPR, 4420 LDS, 0 spills. PROVED conditional 483.80 us/step only vs separate balanced launches, history -0.31ms.

- 00:20 Earlier probe-ab link script saw syntax error after linking because the script changed mid-run. bash -n clean; superseded by ab5 full probe-ab rebuild. Strict gate PASS joined 31 VGPR / 36 SGPR / 8304 B text / 4420 LDS, 0 scratch. No timing yet.

- 00:23 MEASURED step4 same job same host arguments ffn+dense GTT vs VRAM code: 17412 -> 12921 us (21.9 -> 29.6% ceiling); with VRAM args too 12302 us 81.3 tok/s (31.1%). Site_ffn 1745.34 -> 831.36 us (913.98 saved, forecast 587.58); ffn_in 2092.70 ->1393.86 (698.84 saved, 760.14 forecast REFUTED by 61.30, remaining 34.00 us/layer vs 31.19 warm); ffn_out 743.40->515.84. Pair 2439 equal-input parts PASS short and long <=5.7e-7. Future forecast uses 1344/478 us with both switches; no more code-residency credit. CPU MEASURED real joined shared 512 pairs 1.78e-7 vs double, both guards, reset 5 arms PASS.

- 00:25 DERIVED row-owned output screen covers 3072 rows disjointly, 32800 vs 32768 outbound bytes; at 842 GB/s leaves only 3.25 us per STEP over the read floor for 166 target. Not enough to justify an isolated card run.

- 00:30 CPU MEASURED one-grid direct: 3 cards x2 guard edges x2 orders/inputs, exact ids double, relL2 <=2.11e-7 layer30 real router/bias/latent/shared, stale tag refused. 246 host plans across two layouts and negative cases PASS. HIP 6.4 template memcpy compile failed, non-template wrappers fixed; strict 35 VGPR 44 SGPR 4416 LDS 10120 text no spills. DERIVED 268.55 us target saving vs resident input, history no reliable credit; needs whole step.

- 00:33 ffn4 card0 FAILED pick/shared exact comparison in arm 3 of 5. MEASURED diagnostic only (no adoption): site warm 9.55, tiny 9.47, data 10.51, rotate 10.59, data+code 35.29 host / 16.15 VRAM. Input 28.81,28.87,28.55,28.50,52.69 host / 33.61 VRAM; warm drift <=0.13. Rank8 F32 29.96->27.51 BF16 28.69->26.38 (6 inputs <=5e-7, ids same); no trailing flank. Joined 29.56->22.06->29.45 us local, forecast 11.8 REFUTED, at most 7.39us conditional, exact comparison FAILED without per-buffer details. CPU reproduced ISA v_fma_mix_f32 rounding 4.818326124e-5 vs 4.818325760e-5; added rounding barrier and ISA gate, richer diagnostics. 4db07a30 direct CPU bit exact vs replicated all 12 rank-input cases, but also has contraction so HOLD pending new build.

- 00:34 CPU MEASURED corrected direct/paired 12 real cases bitwise, slots poisoned on timeout safely reset, <=2.11e-7 vs double. Strict direct 35 VGPR 10324 text; pick_shared 31/8296; ISA gate PASS. Hardware not yet validated.

- 00:41 CPU strict TP8 direct 10324 bytes 35 VGPR, joined 8296/31, whole 8152/47. Rebuilt direct same hash as real emulator check object; scale/DPP ISA gate PASS. Synthetic report parser accepted complete simulated sequence and rejected missing, failed, reordered cases (not timings). Site4 DERIVED 223.57 us conditional, history no reliable gain.

- 00:43 step5 MEASURED +forward REFUTED: short 12173->12279 us (82.1->81.4 tok/s, 31.4->31.1% floor), long 42206->42354 (23.7->23.6, 9.1->9.0%). +forward_local 12300/42402. DERIVED same-rank 83 pairs max sums 3068.86->3112.34 short and 3095.74->3168.32 long; local 3156.70/3229.38. Early sends save only 44/61 us of converted-kernel time vs 252.8us forecast; change of projection wipes this out. Do not retry. Step5 short base input 1350 output 480 sites 1713, all OPEN.

- 00:47 CPU MEASURED site4 7276->5980 bytes text, 64 VGPR 32476 LDS no spills. FP32 instruction counts unchanged (73 adds, 51 FMA, 160 FMAC, 97 multiplies); global scalar loads 51->23, x4 6->11. Real HC double worst 1.19e-7, 12 paired cases bitwise, 79 packs PASS. TP8 preflight PASS. Step6 MEASURED synthetic short/long +attn+screen 10790/10992 us (92.7/91 tok/s, 35.4/34.8% ceiling); sites 1723/1734, input 1365/1354, output 486/489. Gaps still OPEN.

- 00:48 step6 correction: HOLD +attn (50/60 different tokens), timings above rejected. Original +screen short 12037us (83.1 tok/s, 31.7%), long 41987us (23.8 tok/s, 9.1%). MEASURED CPU all 79 real sites 948 paired cases exact worst relL2 2.01e-7.

- 00:52 early10 CPU MEASURED 16 real three-segment ABA cases 120 and 240 requested groups (BF16 latter 241 actual), F32 and exact BF16 router, both guard edges; all outputs incl slots and counters exact, worst relL2 1.90e-7 vs double. Strict 47 VGPR 72 SGPR 4416 LDS 8720 text no spills. DERIVED 307.5 us/step vs replicated only, no extra credit for rank8. Hardware timing pending, bundled only.

- 00:53 DERIVED 52 waiting workgroups prefetch max 0.38us BF16 per input, plus 2.98 us launch x41 = 137.76us before joins. Drop; no GPU trial for this naive site integration.
- 00:55 MEASURED tp8 TP3 synthetic 41 sequences all exact, whole/joined/whole/direct/whole max-rank medians 30.88/30.88/32.00/33.28/30.48 us incl stamps. Faster flank comparison joined +0.64us (15/40 wins), direct +2.80 (4/40), against direct -6.55 forecast. Reject both for speed: exchange tail exceeds removed read cost.
- 01:02 MEASURED synth step8 synthetic TP3 screened short/1000+ 12070/42148 us -> site4 11901/41962 (-169/-186 vs 223.57), early 11939/42062 (-131/-86 vs 307.5), both 11843/41908 (-227/-240 vs 531.07), 84.4/23.9 tok/s or 32.3/9.1% ceiling; all 132 paired outputs bit exact. Forecast refuted, use combined measured not sum. +slice+heads combo changed 43/64 tokens, do not claim. Largest exact stamped gap sites 1558/1627 vs 200.
- 01:11 CPU MEASURED output-site real 37 edges, 444 peer cases bit exact <=1.94e-7 vs double. First script expected two instead of four GGUF axes, corrected 4e70b719; all11b interrupted by reboot, all11c PASS. 7db24860 guarded ranks, 18 mandatory spans, poisoned local, missing publisher + sticky failure and 37/42 planner decisions. Strict PASS 64 VGPR/64 SGPR/20956 LDS/6876 text, no spills. DERIVED 37*(2.98-0.29)=99.53us marginal, not 204.20 vs old sites. Bundle only, sent to synth. No hardware evidence.
- 01:13 all13.log complete strengthened CPU replay rc=0, 444/444 exact, <=1.94e-7 double, no spills, ISA scale/DPP gate PASS, HSACO SHA identical to strict object. Merge and card gates PASS original forecast only; 22d00157 reprices to bundle only. No FFN hardware run this round.
- 01:14 STEP8 recheck: correct screened site4+early 1558/1627 us sites, 1251/1245 input, 478/478 output; top gap sites 1358/1427. dsexp packed handoff: mixed layer 15 requires raw GU, never use a global packing toggle across A/B. Sent warning to synth + dsexp; synth default F32 router, core --router-bf16 passes its explicit weight flag. guard9 single step PASS, no measurement.
- 01:17 MEASURED offline quartet HIP gate: first 89 VGPR FAIL; forcing 64 caused 132 B scratch/32 spills. Scalar wave team index and one row per iteration 20 B/4 spills; parking streams on dead fold planes 53 VGPR, 60 SGPR, 32476 LDS, 6776 B text, scratch/spills zero PASS. Same HSACO hash via registry and strict builds, site4/out_site unchanged. Loader script first invoked outside src failed to open gate registry; corrected cwd, zero rejected. CPU all 79 real sites 948 paired cases exact vs site4, worst relL2 2.01e-7 vs double. ffn_emu 99 PASS. DERIVED 126.4us conditional vs site4, history near zero, no standalone job. d18358ff delivered to synth as bundle only. No timing credit.
- 01:21 MEASURED synth step9 synthetic TP3 exact 132/132 screened +site4+early to +q480+engram short 11924→11651us (85.8 tok/s, 32.8% of ceiling), long 42017→41730 (24.0,9.2%). Stamped combo sites 1629/1654 vs 200 largest FFN gap; in 1255/1253 vs 294, out 489/484 vs 166. No quartet in this run.
- 01:25 CPU MEASURED prefold: first consumer strict FAIL 66 VGPR, parking streams on fold 67; unroll four packed reads 54 VGPR/60 SGPR/32476 LDS/5948 text, zero spills. Producer width8/12/24 34/33/33 VGPR, 4096 LDS no spills, scale/DPP gate PASS. First CPU alias test wrong (tested unpacked matrix no longer in descriptors); corrected to actual packed pointer. 79 real sites 948 paired cases exact vs site4, worst 2.01e-7 vs double. 10 full ABA projection grids all widths with real Q8 blocks bit-exact vs original, worst 1.33e-7. 237 paired host plans, 2370 corruptions, 3 synthetic rank lists +21 invalid/repeated cases PASS. Registry and standalone HSACO SHA matched. Forecast ESTIMATE -106.65us vs site4, model history zero, alternative only; synth handoff 81fbe887. No GPU timing.
- 01:30 CPU MEASURED prefold against synth 6eeebefc SynthGuard bind+finish: 408 complete lists, 32232 pairs, 2448 corruptions rejected. ab545c7f prefold_compare_groups fixes diagnostic scratch lifetime only: plain does not repopulate workspace on per-comparison rollback. No speed claim.
- 01:32 CPU MEASURED dd852c08 out_site_list 15096 joins across 408 full synthetic lists, 2040 invalid/repeated schedules rejected. 12 guarded real layer29→30 cases worst relL2 1.36e-7 bit-exact incl delayed publish then retry on all three ranks and sticky error. ffn_emu 99 PASS. guard10 one step checked 6760 actual dispatches; no speed measurement.
- 01:35 fixed12 DISPROVED iron-rule exit 2: 15 percent of cold gap x41 = 32.8 us <40. Dropped before coding. Budget script refuted isolated optimality assumption: 64/64/384 +704/704/128 reduces max 6217728→6119424 bytes but saves only 4.57 us at 881 GB/s, not a split recommendation. Replicated BF16 in/out floor 535.26/311.09 us, peer x8 83x2x16KiB 397.04 us, at least 197.04 must overlap.
- 01:36 MEASURED real engine first8 (core, different arm): 10388 us card, 10816 us/token whole 92.5 tok/s ~35.4 percent ceiling; core reports golden short/1200 PASS. MEASURED synthetic TP3 step10 quartet bit-exact 132/132, REJECT control 11653/41753→11610/41739 (-43/-14 vs -126.4 forecast); grids 11454/41598→11465/41611 (+11/+13). No quartet speed credit. Use +grids 87.3/24.0 tok/s 33.4/9.2 percent ceiling. Packing effect not a serial arithmetic proxy, price zero. Evidence proofs/hy41_ffn_quartet/STEP10.md.
- 01:39 HUNG CARD seen in synth/work/cards/step11.log, no FFN GPU run; CPU only. Initial attn_site22 strict FAIL 65 VGPR; park 12 streams in LDS across tile rendezvous, 64 VGPR zero spills all 4 widths, pending CPU real replay.

- 01:42 HUNG CARD coordinator save. CPU first projection double FAIL: nm showed one weak shared out_site_publish across widths, changed to static and padding lanes duplicate last block for DPP. Real layer1 12 cases bit-exact worst 1.23e-7, run terminated 143 before layer30. Full 408 schedules, 17136 attention joins and 32232 combined PASS, 2856 negatives. as-build4 constexpr src=b control 8 compile error corrected, check as-build5 after restart. NO GPU.
- 01:43 HUNG CARD hold still active; no long work or card jobs. CPU progress a21440fb site-progress.log: 36 TP3 schedules with 128 groups per rank, consumers first, actual HSACO capacity 120/180 and restricted 60/9 slots, bounded lost publication model PASS. Pending layer30 and coordinator review; no gain.
- 01:44 HUNG CARD, CPU only: site-progress7.log PASS five object deadline signatures, 36 TP3 schedules and 8-slot stress; deliberately broken early-wait negative control starved producers as expected. No speed or hardware claim.
- 01:46 CPU MEASURED geometry oracle: 15360 rows across five native widths mapped exactly once to 40 tiles; eight unclamped/extra-writer padding mutations rejected. HUNG CARD hold unchanged. No timing.
- 01:48 HUNG CARD. Offline bash -n + llvm-readelf metadata vs build recipe and tiled manifest names PASS all four widths. eded0f57 registry staged only; generated table and binaries not rebuilt during coordinator stop. No performance result.
- 01:49 CPU layer30 at 480MiB terminated 143 again; found all 12 guarded projection allocations retained until exit. Cancelled waiting heavy rerun and unmapped per case after all ABA checks. lean.log and strengthened lost.log PASS real layers1 and30 all ranks bit exact, 24 ABA cases worst 1.52e-7, sticky lost-peer error + unchanged post/streams + cleared counters. Registry regenerated, five module hashes identical, ffn_emu 99 PASS.
- 01:53 CPU e03e4480 binding.log PASS 64464 bound dispatches and 12240 rejected bad replays, 408 full synthetic rank schedules with independent and combined joins. 49261809 guide and timeout tests. Cards reopened by coordinator; new joins pending rule 7 review. Only bundle with synth (167.57us forecast vs existing site4), no GPU credit.
- 01:54 MEASURED synthetic step11b TP3 q480→prefold 11518→11442/41589→41576 (87.4/24.1 tok/s, 33.4/9.2% ceiling) 132/132 byte-exact; reject vs 106.65us forecast. DERIVED 83 pair max-rank sums 2975.36→2921.68 short and 2951.62→3040.42 long. q8exact preferred 11154/41261 (89.7/24.2 tok/s, 34.2/9.3% floor), 132/132 byte-exact. IQ2 arms 48/60 changed tokens, no credit.
- 01:59 CPU c73a1093 MEASURED binding3.log PASS 64464 bound and 13464 invalid incl replay barrier omitted per switch set (q8exact+grids, q480); 60 core engine planner lists/4740 joins mock allocations. Merge replay PASS. No timing.

- 02:30 (Opus takeover) DERIVED split of the block from trace1: see top of NOTES.md. Cold code found as the largest avoidable share, about 750 us per step in the block, from MEASURED ffn4.log warm/data-cold/code-cold arms.
- 02:33 5de294a9 two-bin router threshold dropped (66.83 us below the 200 us line), kept as proofs/hy41_ffn_bins/choice.patch.
- 02:50 CPU code pack PASS on 31 kernels in both forms at two addresses, 41 ends redirected, 5 broken inputs refused. Two errors of my own test on the way: llvm-mc prints short literals differently (now llvm-objdump), and the tail end was read past s_endpgm.
- 03:00 MEASURED on the weight file (CPU): all 41 router matrices, 64,487,424 F32 values, 0 have bits below BF16. The BF16 router holds exactly the same numbers, so it is a storage format and not a rounding. Real engine already runs with it (first11/first12).
- 02:56 MEASURED pack_smoke1 rc=0: one step at position 0 with packed code and tails, ran and ended cleanly, 9159 us on the cards (one step, no comparison).
- 03:01 MEASURED pack_ab1 (rc=0, real weights, one load, alternating): tails 9347 -> 9245 us at 30-150 tokens (3 of 3 rounds, -92/-111/-102), 9937 -> 9745 at 1200 tokens (-192). Packing without tails +14/-8/-4: nothing. 0 of 5564 compared best logits differ in one bit. REFUTED against its own line (200 us) for short texts and far below the 421 forecast. Table: python3 -B work/ab_table.py work/cards/pack_ab1.log.
  - Sites gained as forecast (-2.2 us each, 767/817 -> 662/736). ffn_in gained 0 instead of 2.0 per launch: its cold-code gap of 5 us in ffn4.log does not show up in the step. Launches that carry a tail lose 0.6 us (out +24, values +24, ffn_out gives back 29 of the 35 us the packing brought).
  - A site after the tails still takes 16.1 us against 9.6 warm alone: code in the L2 explains only a third of the gap. Cause of the other 6.5 us not known.
  - The whole token got SLOWER with packed code in this run (10437..10788 -> 10817..10921 us, long 10334 -> 10536): my engine looked every kernel name up twice more. Not a property of the code pack, but no whole-token gain is shown yet.
- 03:02 MEASURED on the CPU (work/lookup.log): the engine looks 1860 kernel names up per step: 237 us today, 475 in pack_ab1 with packed code, 48 with a remembered pointer. DERIVED about 190 us per token for every arm, because recording is serial with the cards.
- 03:07 MEASURED pack_ab2 rc=75: HEAT GUARD stopped it at junction 82/77/79 C, queues idle, clean exit. Missing: long@site, and the profile. Not repeated. What is there (all 0 bits different, 1st / 2nd round):
  - @old 9320/9339 us on the cards, 10486/10601 whole. New lookup 9316/9317, whole 10440/10446 (-46/-155), at 1200 tokens whole 10315 -> 10230 (-86). Forecast 189 whole: about half came.
  - Lookup + tails only before sites (@site): cards 9176/9191 (-144/-148), whole 10364/10322 (-122/-279, mean -200). Tails everywhere (@tail): cards 9204/9216, whole 10354/10306.
  - NOT PROVEN against its line of 200 us: the short mean sits on the line with a wide spread and the long text with @site is missing.
- 03:08 judge.py for flow's wait-free Half B: choose16 moved out of ffn_in into its own launch with shared_act_down: 0 us to book, at most 566 (B1+B2+out against in+out). It adds one launch per layer. flow's 68.03 against 82.00 us per layer is not confirmed. Not built.
- 03:25 joins, CPU only: 79 pairs with real weights bit equal, 0 fail (work/site-join-cpu.log); lists 2109636 launches inside their allocations; flow model 96 runs without lock-up. judge.py books 0 us for this kind (3 of 14 were faster).
- 03:28 join_one, rc=0, commit 05dcd465: one step of the real model with @join on three cards, 1503 launches checked on the real addresses, all exchange statuses 0, logits finite, junction 52 C. MEASURED 9092 us for this single cold step; synth's real13guard had 8924 for its one step without joins (another process, one step each): NO speed statement in either direction. Values not compared on the cards yet.
- 03:35 merged with hy41/synth 766f1ec3 as 5faa0b68: 4 arms incl. +beside@join (489 launches), 8641872 launches PASS, cached = fresh. The merged engine is built, NOT run on cards.
- 03:52 host gap, CPU only: queue test 6000 steps PASS and its control found; lists 0 to 4200 of 4 arms equal (29512692 launches); parts model PASS. Nothing measured on cards yet.
- 04:00 next_one (@next, one step, new site/site4): rc 0, status 0, 1701 addresses PASS, 17 us recording, junction 55 C. No speed claim. CPU: 5 arms with @card/@join/@ahead, positions 0 to 4200, 15998976 launches PASS, 34755912 cached = fresh.
- 04:20 CPU: site and site4 old against new 216 cases equal; queue test with the starved query PASS.
- 04:23 next_two (@join@card@next, engine merged2, two steps against @lean in the same load): rc 0, 2 of 2 steps recorded ahead, 0 of 6 best logits differ, 2940 addresses PASS, junction 58 C. No speed claim.
- 04:22 synth real17speed2: @join REFUTED on the real model, 243 to 298 us slower on the cards in 7 of 7 cases (forecast was a gain, label ESTIMATE). Closed. @card wins 170 to 190.
- 04:30 ahead_two (X@card@site: @lean, @next, @ahead, two steps each, engine merged3 0a64ca5c): rc 0, status 0, 5112 addresses PASS, 0 of 6 best logits differ for both forms, junction 45 C. ONE step, no speed claim: new token 9312 / 9078 / 8542 us. Stall before layer 1: 218 us (rows 402 us after layer 0); none before 11, 21, 31.
- 04:40 stall before layer 1, CPU only (work/uring-fixed.log, medians, time until the 16 rows of layer 1 are there): plain 375 to 385 us, registered files and pages 366 to 371, drive kept awake by single reads 346, both 331. REFUTED as a cure (218 us needed); not built in. A RAM table of often used rows: only 5 % of the triples of generated text (110 tokens) were seen before, 41 % in the 3000 tokens of long.i32. REFUTED for new text. Left: the whole table part of layer 1 in RAM (a quarter of 35.6 GB = 8.9 GB), or drafted tokens, whose rows can be read during the step.

## 04:4x ahead_speed: X@card@site with @lean, @next, @ahead, @lean in one load (engine merged3 0a64ca5c, source 77046e69, proof hy41_ahead, rc 0, junction at most 81 C)
MEASURED us, medians, cards / token to token. Every best logit bit equal: 0 of 126, 3633 and 450 differ for each form. All steps recorded ahead, 13632 addresses PASS.
| tokens (steps) | @lean, first | @next | @ahead | @lean, last |
|---|---|---|---|---|
| NEW, case new (119) | 8433 / 9571 | 8394 / 9304 | 8610 / 8642 | 8495 / 9802 |
| NEW, case en (11) | 8329 / 9392 | 8314 / 9280 | 8587 / 8625 | 8324 / 9368 |
| NEW, case long at 1200 (11) | 8922 / 10033 | 8890 / 9798 | 9120 / 9159 | 8987 / 10391 |
| PROMPT, en (30) | 8309 / 8558 | 8297 / 8378 | 8320 / 8351 | 8312 / 8588 |
| PROMPT, long (1199) | 8824 / 9085 | 8810 / 8897 | 8830 / 8860 | 8825 / 9144 |
- New token: @ahead 929 to 1160 us less (case new), 102 to 104.5 -> 115.7 tok/s (DERIVED). Prompt tokens: 207 to 284 less. Between the steps 30 to 39 us are left (goal: under 60). Proof HOLDS (at least 700 and 150 asked).
- One round of @next and @ahead each. The two @lean differ by 231 us at new tokens, so the size of the gain is known to about that.
- What is left at a new token: a card has nothing left to start before layer 1 for 174 us (median, worst 518, in 119 of 119 steps). It is inside the time on the cards. Before layers 11, 21, 31: never.

## Why the forecast for @join was wrong (asked by the coordinator 04:22)
Forecast 126 us less (DERIVED) + up to 145 less (ESTIMATE). MEASURED 243 to 298 us MORE, 7 of 7 cases, so 370 to 420 us beside the DERIVED part.
1. Counted twice: the 145 us (cold code of the site) are what `@site` saves, and the arm it was compared with already had `@site`. The joined kernels are not in the pack list, their sites start cold again. DERIVED: at most about 145 us of the miss.
2. The 126 us took 1.6 us per launch as an average over ALL launches. Whether a dependent launch behind a barrier costs that when the next one is already in the queue was never measured for these pairs.
3. The other 225 to 275 us (about 3 us per joined launch) are NOT explained: no stamps of @join exist. Possible, not shown: the mixer starts only when the last group of its tile ends and needs the sums of seven other tiles, so the slowest tile holds all of them; the larger kernel allows fewer groups at a time.
Lesson for kernel_model: fuse_dependent stays at 0 us or worse; compare with the best arm including @site; a fusion loses the code loaded ahead for its second half.
- 04:46 CPU: queue test of @ahead rebuilt from 77046e69 (merged3): PASS 6000 steps, 3687228 launches; control with both windows in one half FAILS as it must.
- 04:53 CPU: verify step forecast (ESTIMATE) and accepted lengths (MEASURED, 588 anchors): see VERIFY-PLAN.md. Nothing built, no card run.
- 05:15 CPU: k-row dense products, first form (924e3e9e): bits equal, simulator ESTIMATE 577 us per further row at k = 4. ffn_in and ffn_out 3.5 to 4.2 us per layer and row: exchange over 16 lanes per row and unit.
  Two units in registers with four rows spilled 4 registers; 16 activations per lane and row in vector registers do not fit 64 registers from three rows on.
- 05:35 CPU: ffn_in and ffn_out with one output row per lane and activations in scalar registers (DeepSeek's split, 9b735d23), gate + q_a + kv_a in one launch: 194 us per further row (sim3), bits equal.
  Lessons: (a) a product with 25 groups fills 25 units only and hides nothing, put it into the launch of a larger one with the same input; (b) two branches that start with the same scalar loads get them merged
  and kept twice (12 spilled scalar registers): hide the pointer in one branch; (c) read launch arguments where they are used, not before the products.
- 05:40 CPU: barriers of ffn_early read in the object: no wave can skip one and meet a later one, see NOTES.md.
- 05:50 CARD rows1 (hy41_rows_dense): REFUTED as a bundle, 735 us per further row MEASURED against 194 claimed, limit 323. ffn_in alone causes the miss (59 us at every k); the other four are 166 per further row against 135 simulated. Per kernel, card/simulator:
    simulator 8a40d2d72d96; card MEASURED
    layer product          one row        k=1          k=2          k=3          k=4     (card/sim us)
     14  out           24.17/22.21  25.61/22.48  24.80/23.06  25.54/24.14  27.44/25.18
     14  gate          22.87/22.08  25.24/22.51  28.02/23.03  30.17/23.19  31.27/25.35
     14  q_a+kv_a      11.27/12.17  15.52/16.95  16.90/17.26  20.96/22.70  22.33/24.15
     14  gate/8        23.61/22.25  23.85/22.70  24.35/23.02  25.52/24.01  29.08/25.88
     14  q_a../8        8.60/ 8.63  10.34/10.94  10.66/10.65  13.34/13.81  15.06/15.44
     14  attn_in/8     29.36/27.68  29.56/28.20  30.16/28.25  31.01/28.68  33.10/29.64
     14  ffn_in        17.52/17.28  59.65/18.45  59.30/18.66  59.50/19.40  59.20/19.83
     14  ffn_out       10.71/11.79  12.71/12.01  13.21/12.63  13.85/13.91  14.87/14.97
      9  out           13.05/12.68  14.53/12.82  14.41/13.61  15.08/14.01  15.57/14.82
      9  gate          13.94/12.68  17.96/17.43  19.67/17.49  24.16/22.94  25.50/24.42
      9  q_a+kv_a+ik   11.45/12.17  15.77/17.02  17.29/17.31  21.22/22.75  22.57/24.21
      9  gate/8        12.86/12.67  14.48/12.88  14.55/13.22  16.32/14.27  17.11/16.03
      9  q_a../8        9.32/ 9.24  10.95/10.65  11.20/10.74  13.68/14.03  15.28/15.40
      9  attn_in/8     20.16/18.90  20.72/19.39  22.26/20.10  23.89/22.33  27.35/25.85
    without ffn_in: mean card/sim - 1 = +4.5 %, mean of absolute values 7.1 %, range -9.1 to +30.1 %, 65 kernels
- 06:03 CPU: why ffn_in takes 59 us. Tried: L1, then L1 and L2, choosing the set by plain address bits (private simulator copies, rows/setrun.sh, set-*.json): 19.8 us as before, so this form of the idea is REFUTED. Not separated so far: which of the three segments is slow.
  Lesson: an idea with a fitting pattern (router rows 6144 bytes apart meet 2 of 64 sets) still did not reproduce the number. Lesson 2: one lane per output row reads contiguous places only if the unit is small (experts 196 to 272 bytes) or the layout is made for it (q8s); long rows are a separate case and were not covered by any calibrated kernel.
- 09:45 CPU: lane12 explained by a page cache per unit (48 entries, 3 cycles a miss), see NOTES 09:53. My first idea (cache sets) was wrong, the second reproduces the number at every k and leaves 22 other kernels alone.
  Rule: count the 4 KB pages one GROUP touches at the same time; above about 40 a dense kernel gets slow. One row per lane needs tiles for long rows.
- 09:52 CPU: k-row expert down, simulator us per launch at k = 4 (IQ4_XS 41 experts / IQ3_S 39): quarters of an expert one after the other 61.7 / 71.6 (host clock); four waves on the four quarters together 44.8 / 42.7; lookahead changed 45.1 / 42.1 (no gain).
  Lessons: (a) parts of a unit that share cache lines must be read at the same time: level 2 is overwritten within 4.5 us, each line came 2.2 to 3.5 times from card memory; (b) four unrolled forms = 31 KB, refused by the code gate; one- and two-row forms = 13 KB;
  (c) pin the result of every step with an empty asm, else the compiler moves the last multiplications of all steps to the end (59 instead of 35 live registers); (d) s_barrier waits for all loads under way, so no barrier behind the first weight loads.
- 10:10 CPU: k-row down passes both checkers. First they refused it: (a) an || chain in front of the first barrier becomes a branch on vcc; one number read with v_readfirstlane gives a scalar compare;
  (b) a division by a value known at run time brings v_rcp and conversions; 240 shares on 24 strips make the strip share / 10, the rest are constants. Neither touched a value, but run the checkers BEFORE calling a kernel ready.
- 10:10: after every build run sums.sh; a stale manifest stops the probe at once (rc 1, empty table).
- 10:46 CARD rows2 (hy41_rows_tiledown): REFUTED on all three points, bits equal in all cases. us per launch, MEASURED (simulator b7528db12e72, ESTIMATE):
  | kernel | one row | k=1 | k=2 | k=3 | k=4 |
  |---|---|---|---|---|---|
  | ffn_in lane12 | 17.36 (17.28) | 59.73 (18.45) | 59.12 (18.66) | 59.59 (19.40) | 59.29 (19.83) |
  | ffn_in tile12 | 17.37 (17.28) | 55.53 (19.38) | 56.05 (20.12) | 56.82 (21.06) | 57.05 (21.98) |
  | down IQ4_XS | 18.73 (16.78) | 21.57 (16.30) | 35.85 (26.66) | 46.53 (31.31) | 61.44 (44.64) |
  | down IQ3_S | 17.58 (18.96) | 19.40 (17.52) | 29.47 (24.20) | 40.91 (30.68) | 49.02 (37.23) |
  The PAGE CACHE explanation is REFUTED: reads next to each other are just as slow. It was fitted to one case and must not go into the shared simulator.
  Down: a further row costs 443 us per step over 34 layers at k = 4 (DERIVED; limit 380), against 624 for one launch per row: still 181 us better per row, 543 us per step at k = 4.
  Lessons: (a) a parameter fitted to one number explains nothing until a second case is measured; (b) the card needs 1.32 to 1.38 times the simulated time for down at k = 4 but 1.12 or less for one row: forecasts for k rows need that factor.
- 10:39 Reference in batches of 64 known tokens: same tokens, but result_norm up to 8.5 %, value rows 4.4 % apart from the one-by-one dump, 43 of 4428 expert sets differ. One by one after a resume: equal bit for bit.
- 11:46 CARD rows3 (hy41_rows_walk, card 2): HOLDS on all points, bits equal in all cases. us per launch MEASURED (simulator a890e46bd983, ESTIMATE):
  | form | one row | k=1 | k=2 | k=3 | k=4 |
  |---|---|---|---|---|---|
  | ffn_in walk12 | 17.45 (17.28) | 17.85 (17.17) | 21.44 (18.96) | 27.30 (23.57) | 33.98 (26.94) |
  | lane12, all | 17.33 | 59.10 (18.46) | 58.71 (18.68) | 58.82 (19.41) | 59.26 (19.83) |
  | lane12, Q8 matrices alone | | 15.05 (15.05) | 15.67 (15.83) | 16.50 (17.03) | 18.10 (18.88) |
  | lane12, BF16 router alone | | 52.02 (19.80) | 52.13 (20.29) | 51.75 (20.61) | 52.17 (21.08) |
  | down IQ3_XXS | 15.74 (17.62) | 18.39 (17.98) | 26.33 (23.09) | 36.75 (32.37) | 43.58 (36.17) |
  CAUSE of the 55 to 60 us at one row: the 8 groups of the BF16 router. They alone take 52 us, everything else 15. Why the card needs 2.6 times the simulated time for them is NOT known.
  walk12: a further row costs 226 us per step at k = 4 (claimed 132; one launch per row 712). k = 2: 164.
  Lessons: (a) a launch is as long as its longest group: a small matrix in few groups can set the time of all; (b) test the parts alone on the card before building an explanation;
  (c) simulated k-row time x 1.26 to 1.38 = card at k = 4, again. Left over: lane12 for Q8 with the router spread over many groups could beat walk12 at k = 3 and 4 by up to about 10 us per layer (ESTIMATE).

## S3, 12-25 13:05 to 13:30
| idea | result | why |
|---|---|---|
| routed_up split over the cards (sum z first, then a third of the columns) | DROPPED on the CPU | ffn_out at 3.3 instead of 6.7 MB: 11.50 -> 7.47 us (SIMULATED 3d90b9a1ce3b, bits equal to the double check). The sum over the cards needs one more exchange: collecting 3.5 to 4.0 us (MEASURED, split_pick), at most 1.9 of it behind the shared part. DERIVED 0 to 80 us per step before skew |
| the same by rows (z and shared inner to all cards, each card finishes 1024 rows) | DROPPED, DERIVED | same bytes, nothing hides the wait; the site after it sends a third, worth about 1 us |
| shared down beside the CHOICE of the experts, ffn_out only routed_up (switch +parts) | PROVEN ON THE CPU, handed to synth | ffn_out 11.78 -> 9.24 us; shared_parts 4.77 us beside a choice of 7.2 us that reads no weights (SIMULATED 3d90b9a1ce3b). 0 of 12288 values differ from the live kernel. Weights stay as they lie, 24 KB more card memory |
Rows a group in shared_parts: 16 -> 6.31, 8 -> 4.77, 6 -> 4.91 us: the depth of the chain counts, not the bytes.
LESSON: look for idle card time inside our own launches first: a launch of one group (choice, norm, site) leaves the card empty, and a launch without a barrier may run beside it.
Scripts: work/s3.sh, codepack/tools/s3_out_probe.cpp.
