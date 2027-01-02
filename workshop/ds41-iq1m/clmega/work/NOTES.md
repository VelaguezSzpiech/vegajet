# clmega, Opus since 12-25 02:45 (notes of the former agent: old/NOTES.astra.md)
- **Staging:** overnight/staging b66507d7 = merge of f174b892 (mega6), merge_gate rc=0. Switches stay OFF by default: the mega6 selection passes EXACT but is not bit-equal to the old path. mega7-bits1200 shows a changed expert SET (six rows, layer 28 row 4: 289 out, 213 in) after a rounding difference that starts in layer 0. Changing chosen experts needs the user. Not pushed, main untouched.
- **Selection:** one row 0x6497ffe, six rows 0x44b5ffe; bit-equal to it and faster at six rows: 0x164b5ffe (+mixpair +csameta), with +livegrid+flat about 1.0 ms at both positions (mega8). Environment VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool. Build b/r26 (ed550552), kernels mod/m9 (m8 + 4 flat); r25/m8 is the older one.
- **Trace tools:** clmri 2f951d3d follows the router to card 1; `gate/crit_refresh.py TRACE POS COMMIT ARM CLEAN_M1 CLEAN_M6` keeps only steps within 2 % of the clean medians. GOAL.md, DIAGNOSIS.md, catalogs/critpath are on mega6. Tables: tmp/table.py, cards: tmp/ranks.py.
- **mega7** (TRIALS.md): mixpair_m6 -90/-117 us, csameta -36/-183, livegrid 0. Card 0 is no longer alone on the path; cards 0 and 2 (24 heads each) are level, card 1 (16 heads) waits.
- **Scripts:** mega8.sh (speed, `trace` as third argument), strict.sh (bit-equal subset), bits2.sh (which switch keeps the bits), arms.eval.py LOG (paired differences), args.check.py TRACE (recorded arguments). All wait for 41 GiB of free RAM.
- **Bit-equal subset (mega7-strict16/1200):** one row kavram codevram prep engram tap collapse beginfast headpar unioncache csanew router1; six rows the same without csanew, +mix +m6z +router1 +mixpair. Identical to the old path, EXACT PASS; candidate for the default without a rounding change.
- **Branch iq1m/clmega-flat (12-25 03:36):** f174b892 + mixpair + flat without csameta, flat as real switch (name flat, bit 27, 9c092bef), build b/r27, kernels mod/m9, mega9.sh. Gate rc=0 from b66507d7. csameta stays on iq1m/clmega and iq1m/clmega-csameta. Both proofs have used their two speed runs, so mega9 is an exactness run (-m exact): its times are no gain.
- **One row after mega8, where it goes** (parts.py TRACE ROWS ARMS; per launch): dense Q5_K launches are at the law 3.1 us + bytes/897 + 0.45 us per M weights (12288x1280 22.7 of 22.2, 5120x3072 23.8 of 22.2, 5120x768 7.9 of 7.9); only the two mix pairs are above it (20.9 of about 16, 20.3 of about 15).
- **Priced and dropped (one row, DERIVED):** projection of q_a/KV split over three cards: saves 7.3 us per layer, exchange costs about the same. Rows of o_b from cards 0 and 2 to card 1 (bit-exact by rows): at most 5.9 us per layer minus 2 to 3 us exchange, 0.1 ms. Head groups staged against each other: attention is one latency chain of 40 us, 105 against 104 us. Dense weights stored as int8: 0.26 ms, 31 % more memory.
- **Open:** csa_m1 at 1,200: 42 us, about 19.5 explained by its loops (0.41 us per window row in the launch without merge); check the 8-plane merge first. dsmoe probe_nb never reached the cards. row1pairs of dsmoe (bit 26 collides with beginfast). Trace columns 13-18: grid z, block y, block z, group segment, argument bytes, arguments in hex.
- **Found (one row, 1,200):** with switch rawsel csa_m1 reads its selection list (one scalar read per row, 16 in a row per wave) from host_stage_ + 0x5A400, uncached host memory, on all three cards in 38 layers (hostptr.py TRACE ROWS ARM LO HI on mega8-trace-p1200). Simulator with the list in card memory: 22.4 us, the step 42.3; launches without a list differ by only 3.5 to 3.9 us (16.7/20.6, 6.0/9.5). csasim/probe.cpp. Remedy: copy the 2 KB once per selector layer (8 of 40) into csa_union of each card, same order, so the same bits.
- **Staging:** f0ea58e1 = content of iq1m/clmega-flat 9c092bef, gate rc=0 for the branch from b66507d7 (mega9 EXACT PASS). From staging itself the gate still names 51285bb0 because of the reverted merges in the history.
- **Round 3 (04:00 on):** branch iq1m/clmega-idx 3f32ebb0 = flat + sellocal (bit 28, 332807bb) + idxpar (bit 24, new meaning: index BF16 products in one launch). Build b/r30, kernels mod/m10, scripts mega12.sh (5 arms), chain12.sh. Bit 28 was csameta on iq1m/clmega-csameta: give it a new number if it returns. Merge gate from b66507d7 rc=0. bfm/ and mix/ hold the simulator probes with real weights. Masks: one row 0x1f597ffe, six rows 0x1f5b5ffe = everything on.
- **Speed runs:** start them with `taskset -c 9-11,21-23` (kept free for the engine), never beside own CPU tests; cpuwatch.sh records where the threads run.
- **Staging after mega12:** merge of 3f32ebb0, content identical to iq1m/clmega-idx, gate rc=0 from b66507d7. Best selection: one row 0x1f597ffe, six rows 0x1f5b5ffe (12.028 / 32.660 ms at 1,200; 10.608 / 28.756 at 16). Both proofs have one or two card runs used; do not repeat for small steps.
- **Structure, one row:** dag.py TRACE ROWS ARM gives the step from true dependencies. Proposals with ram-prove PROVED, not built: proposals/state-on-all-cards (-301 us), proposals/router-gu-one-launch (-268 us, needs logits visible after 12 us); with both about -0.56 ms. The goal of 6.67 ms needs shorter kernels or fewer bytes, not another order.

## Round 5 (2026-12-25)
- **Bytes, one row at 1,200** (bytes_floor.py, tmp/bytes-floor.txt; splits checked against the trace arguments): 2,961 / 2,030 / 2,277 MB on cards 0/1/2. At 842 GB/s: card 0 alone 3.52 ms, block after block with the busiest card 3.70 ms, everything even 2.88 ms. Reading does not forbid 6.67 ms. In the way are today's kernels: matrix launches on the path take 7.26 ms (314 launches), other launches 2.85 ms.
- **Proposal 1 (state on all cards), misses** (proposals/state-on-all-cards/misses.py, tmp/misses-state3.txt): 128 to 131 fewer experts in total. Loses with drafts on prose. Not built. Routes are the held-out recordings splitS, not the accept prompts; time per miss comes from two prompts only.
- **Probe ovl/** (ovl.cpp, w.hip, run.sh; card run ovl1): (a) time until the router logits reach the host, (b) overlap in one queue with a waiting kernel as positive control, through ROCr and through our own runtime. Decision for proposal 2: logits visible within 12 us in the arm "one launch".

## Round 6 (2026-12-25): one-row experts, ovl1
- **ovl1** (ROCr part PASS; the KFD part crashed: clstate's older runtime objects linked with clmega's newer header, fixed as ovl/ovl_kfd2, not repeated). One queue never overlaps, also without barrier and fences; the control overlaps in two queues. Logits after the lead-in: router alone 6.86 us, one launch 9.24, all done 26.68 -> 21.29 us. The zero contains the lead-in's completion signal: on dag.py's scale (router 10.4) one launch is 10.4 + 2.38 = about 12.8, over the limit of 12.
- **Card clock is 25 MHz**, 40 ns per tick (checked against the host clock over 5.5 s).
- **e1/** probe.cpp + sim.sh + whatif.sh: one-row gate/up and Down with real weights, recorded routes, grids of the trace. rows1.cpp: clunlock's down_rows with one expert per token as stand-in for a balanced one-row version.
- Grids: six experts are always on every card with a third of their rows. Down starts 640 groups, 320 have rows (5.3 per unit: 6 or 5). Q1_0 gate/up: 39 rows per group in 48 places. IQ2_XS gate/up: 576 groups, 9.6 per unit, two rounds of 6.
- **After a writer** (after_writer.py): q_b after state_prepare (writes to both cards) 22.56 us, on card 2 without 22.72; shared gate/up after the router's host write 13.92, without 14.08. No penalty. post_y -> mixpair has no control.
- Gate/up IQ1_S: 42 us on cards 0 and 1, 38.6 on card 2, in nearly all layers. Not explained.

## Round 7 (2026-12-25)
- **Staging c0eaeaf9** = d945f528 + `downrows` (bit 30, off by default; work of clunlock, squashed because their history holds removed probe symbols). merge_gate rc=0. Fallback cases: CPU tests test_iq_m6_step (every rule of down_rows_fits) and test_iq_prefill_flow_m6 (RAM misses, width 256), both rc=0 on b/r32; mixed shapes in clunlock/work/opus/sparse.log. Best six-row mask with it: 0x5f5b5ffe. Do not combine with taskdirect.
- **Builds:** b/r32 (36284bbf) with mod/m12 (116 kernels); kernels rebuilt from the merged sources are byte-identical (rebuild_same.sh).
- **routergu refuted** (bit 31 free again, promised to dsmoe's row1pairs): logits reach the host 2.4 us later per layer, which eats the shorter launch.
- **PATH lines list card 0 only.** An `active` text for a kernel on card 1 or 2 needs its own log line; else run_check gives rc=90 although it ran.
- **sim-misses.tsv** (sim_misses.py): launches where the simulator is more than 10 % off, for the coordinator's memory rule.
- **dr1/** one-row Down IQ1_S by output rows (prototype, all variants bit-equal in the simulator, no card run yet). Findings: a 16-byte lookup is served 8 lanes at a time, 16.1 cycles with random addresses (measured, ops1.log); 96 of them x 8 waves are the floor of this design. Placement of the entries does not matter (banks.py: 12.1 turns for every mapping, floor 7.9). Column-wise staggering of the weights does not work: 150-byte rows share cache lines. The compiler puts vmcnt(0) before every barrier, so loads issued before it are waited for.
- **State at the restart (12-25 09:56).** iq1m/clmega-idx 84e112af, tree clean, = staging c0eaeaf9 + one-row Down (switch `downrows` at one token, proof iq1-down-row1, PROVED 378 us, 359 with history) + dsmoe's `row1pairs` (bit 31, 8598d3f8; merge fix: card 0 takes its barrier counter from ws.pair_sync, zeroed at start; before from a scratch word nobody zeroes).
- **Final one-row Down kernel:** ops/kernels/vj_ds41_iq1m_down_row1_iq1s.hip (source of the prototype: dr1/dr1s.hip). Simulator 32.2 -> 17.6 us, 18 of 18 bit checks on layers 4, 7, 15, 20, 25, 30 (dr1/same.log), 64 registers, 5,068 bytes. Column staggering fails, wave staggering works (4 waves load before the table barrier, 12 behind it).
- **Hang check of the pair:** needs all 240 groups at once; 52 allocated registers = 4 waves per SIMD = 4 groups per unit x 60 = exactly 240, no reserve. Safe with one queue (launches of one queue never overlap, ovl1). Do not run it beside another launch that waits on the same card. Its timeout is 20 s at 25 MHz (500,000,000 ticks). Card probe of dsmoe: barrier 0/341/0, parity exact.
- **CPU tests on 84e112af:** all rc=0 in five switch settings except prefill_m6 and prefill_flow_m6 with a one-row mask (0xdf597ffe): the test mock does not support it, staging c0eaeaf9 aborts the same way with 0x1f597ffe.
- **NEXT STEP:** mega14 was submitted at 09:54 and refused (restart); it never ran. b/r33 + mod/m13 are built from 84e112af, dry run and preflight rc=0. Loop cycle 11 stands at CARD. Start again (VJ_DESC is needed):
  systemd-run --user --collect --unit=clmega-mega14 --setenv=VJ_DESC="[quote removed]" -p StandardOutput=file:$PWD/tmp/mega14.out -p StandardError=file:$PWD/tmp/mega14.out $PWD/mega14.sh mega14-p1200 1200
  then `mega14.sh mega14-e16 16`, arms.eval.py, LEARN, squash into overnight/staging (one commit per proof; the branch history holds the withdrawn routergu, merge_gate names 7d3dd0a7).

## One-row gate/up IQ1_S, first prototype (25 December, work/gu1, simulator b7528db12e72, layer 7)
- gu1.hip: one output row per lane, 60 groups of 1,024 lanes, table 16 B x 2,048; 57 VGPR, 5.4 KB code. All 3 launches bit-identical to gu_row1.
- Not faster: 40.3 us against 38.1 us (trace 42). Fixed part 11.4, each of the 3 rounds 7.2, splitting the activations inside the kernel 7.2 us.
- Without the split 33.1 us. Next idea: split in the kfd_memcpy_u32 launch that runs right before gate/up on all three cards (x is ready by then). Then shorten round and fixed part.
- prefill_m6 / prefill_flow_m6 aborts at the fast selections: test assumptions about switch flat, engine right; fixed in 2002e1fe.
- Estimate for one-row gate/up IQ1_S (ESTIMATE, not built): floor about 30 us of 38 (48 blocks x 32 lookups x 16.1 cycles = 14.5 us of local memory; 8-byte tables halve that but add 4 shuffles per 8 weights, about 21 us of arithmetic).
  At most 14 x 8 = 112 us per step, split moved to the copy launch included: below the 200 us rule. Do not start without a second gain in the same launch.

## State, 25 December 10:40
- mega14-p1200 (r34 = 212ed796, mod/m14): paired both switches -446 us [-616,-295], one-row Down alone -189 [-379,+103] at CPU load 25; mega14-e16 exact. Staging b7affe7f.
- Traces mega14-trace-p1200 and -p16 done, catalog refreshed (old one: work/tmp/critpath.mega12). Card: Down IQ1_S 20.8, IQ1_M 20.0, IQ2_XS 25.9 us; 441 us per step less kernel time.
- mega14r-p1200 void: VJ_IQ_SWEEP_REPS above 61 means 3. mega14r.sh now has 61. The proof has used its two card runs, so a third needs the coordinator's yes, and a quiet machine (load below 10).
- crit_refresh was run with b7affe7f (same code as the build 212ed796, final proof files); staging 1528cac1, merge gate rc=0.

## 12-25, round 9: early file check, 64-bit masks, r64, mega15
- `core/ds41_iq1m_module_check.hpp` (b5335116): list of kernel files from the program's own bytes, 92 files in 0.7 s. mod/m10 names all 5 missing files and 5 kernels; damaged and missing files found. Compared with mega14-p1200: every file the run loads is checked, except gu_m6s1_* (5, optional). VJ_IQ_SWEEP_REPS outside 1..61 is refused.
- 4efb8d1b 64-bit masks; bit table at the end of COMMON.md. 084bc31c merges cldense's r64 (bit 40). r64 goes before row1pairs for O_A/O_B, so its gain on top of the pair is q_b + head + the rest, about 250 to 300 us, not the 457 of its proof.
- r35 = 084bc31c, mod/m15 (120 files). mega15.sh: arms 0x1f597ffe, 0x5f597ffe, 0xdf597ffe, 0x100df597ffe, 61 repetitions, go15.sh = 1,200 then 16 (unit clmega-go15, log go15.log).
- Gate/up and Down in one launch at one row: 40 pairs per step on card 0 (fuse.py), 2.4 us per boundary (forecast of the O_A+O_B pair) = 96 us. STOPPED, under 200. Reopen only if mega15 shows arm 2 against arm 1 far above that.
- onelayer: descnc bit-identical, peerx wrong; bundle and descnc wait for their own exactness run. dspark merges without conflict (0), its run body-v8-ab1 never got cards.
- mega15-p1200 (11:04) never ran, holder limit. Memory per card with r64 (B, cards 0/1/2): dense 2,589.8/2,186.1/2,589.8 M, r64 1,362.9/959.2/1,362.9 M, experts 27,731.4 M, 36 slots 163.7/81.8/163.7 M, external 900 M: total 33,681.1/32,791.8/33,681.1 M of 33,688.6 M (31.375 GiB). S302r64.place = S302 less 26 experts (evict.py), 13,188 to 13,162 resident; misses per one-row step on held-out prose 1.734 to 1.769, code 0.490 to 0.497 (about +0.01 ms, the same in all arms).
- onelayer intertok_both2: intertok not bit-equal (21 of 32 steps), stays out.
- r36 (f3529107, r64 without head) fits: 33,596.2 of 33,683.3 MB at 31.37 GiB with the full S302, no experts lost to the limit. mega15c-p1200 (11:50): start fault, page = pointer page of the SDMA queue of card 0 (va_replay.py), cause open; Hy4.1 had the same kind at 11:10. r37 = r36 + b9811fad. One repeat (mega15d) by order of the coordinator; if it dies the same way: stop and report.
- mega15e-p1200 (r37, 60 pairs, load 36, slide on, no fault): Down -428 [-550,-274]; pair on top -65 [-218,+67]; r64 against the pair -323 [-415,-202]; all -764 [-807,-533]; medians 11.569/11.370/11.467/11.068 ms; bit-equal; e16 exact. pairs.py gives all pairs of arms.
- Trace mega15e-trace, card 0, us per launch: q_b 22.7 to 19.0, O_A 17.6 to 16.6, O_B 22.7 to 18.6; pair 40.5 against 40.3 separately, so it saves nothing. Simulator for r64 16.71/14.51/16.68: 10 to 13 percent too fast. Output head 290 us.
- r64 price: 13,823 to 13,259 experts at 31.5 GiB: 69 (code) to 168 us (prose) at one row without draft; with draft 155 to 364, six rows 379 to 2,179 us (memcost.py with 1.211 GB per card). Net 155 to 254 us.
- The catalog pos1200_m1 is still that of mega14 arm 2 (with the pair); the path without it is tmp/crit15.1. mega15 has no six-row trace, so no crit_refresh.
- Staging 9ddc48ad = 7976ef30 (address slide) + ef23608c (accept) + r64. Trial tree wt-ds, tests ct-ds.sh.
- Next stack: csaquad (b67891af, its proof and real rows are open), clunlock gurows (32) and gurowsq1 (33) with six rows, VJ_IQ_M25_FAST. One-row base 0x5f597ffe.

## Round 10 (13:54), resume here
- Staging f64b517d = tree of clmega-idx edbf69f3 (clpipe 9425c4ec, csaquad 42, gurows 32, gurowsq1 33, downtyped 43, card guard, start check for optional files). Built as b/r38 with mod/m16. Staging got clean merges without the old history of clmega-idx (four commits there fail the merge gate).
- clmega-idx is one ahead: 2df3186b VJ_QUEUE_FLUSH (from Hy4.1 0bfaf846, plus copy queues and second compute queue; mock test in t/qstart). Into staging after mega16. CORRECTED: in iq_prefill_decode the copy queue of card 0 is the FIRST queue of the process (prime_uploads before activate_compute_ranks), so Hy4.1's reason (no slot yet at the MAP) DOES fit our fault.
- mega16 runs from unit clmega-go16 (go16.sh: p1200, e16, trace), log go16.log.
- Then: pairs.py, points, crit_refresh with arm 3 of the trace, next run mega17 from csasix (clattn), oaobchain and qshare (clrace1), dnpub, waitcopy, listwait (clrace5), rawpost (clrace6), layout p8 (cldense).
- Bits: UPDATE 161 in COMMON.md is the table.

## Reset by the user, 14:0x: track 1 = stability (TRACK.md), this lane only
- csaquad (bit 42) reverted, not used again. Six-row kernels downtyped/gurows/gurowsq1: exact in mega16-p1200, speed not measured, track 3.
- Start test: tools/vj_start_test.cpp (order of iq, no model), tools/start_loop.sh (fresh processes in one card job), CPU test tests/test_start_test.cpp. Build b/r39, kernel folder main/work/holder/mod.
- Not covered by it: loading weights, registration of the RAM store, attaching to a holder.
- 7 faults in 159 starts without slide: 10 clean starts happen by chance in 64 % of cases even without a cure; about 67 clean starts give 95 %.

## HANDOVER 2026-12-25 (lane closed by the coordinator: one supervisor, at most three workers)
State: staging c91524bf = clmega/src 42c9a845 (same tree). merge_gate PASS; queue tests, start mock, flow_m6, p2p_chain_m6, m6_step, prefill_flow_m6, prefill_m6, index_m6 rc=0 under four masks. csa_m6 and the tests after it were STOPPED unfinished at the handover (ct39.log); they passed on f64b517d, before the csaquad revert. Run them again before the next speed run.
All commands from clmega/work, W=$PWD.
1. Build:      taskset -c 0-8,12-20 nice -n19 ./start39.sh          -> b/r39/iq, b/r39/vj_start_test (cached objects; for a new build change r39 and the folder m17 in the script)
   Kernels:    SRC=$W/../src GATEBIN=$W/gatebin38 taskset -c 0-8,12-20 nice -n19 python3 buildmod.py NEWDIR   (writes mod/NEWDIR; m17 = m16 without csa_quad)
   CPU tests:  OPTS="none 0x5f597ffe 0x5f5b5ffe 0x8035f5b5ffe" taskset -c 0-8,12-20 nice -n19 ./cpu_tests.sh
2. Trial tree (clean commit on staging without the old history of clmega-idx, which fails the merge gate):
   cd main/work/staging; N=$(git commit-tree <tested commit>^{tree} -p HEAD -F message.txt)   (author and committer set to VegaJet Coordinator)
   python3 -B ../../../gate/merge_gate.py . HEAD $N && git merge --ff-only $N
3. Combined run: git -C ../src rev-parse HEAD > mega17.commit (must equal b/r39/commit); ./mega17.sh --cpu 1200 (dry and preflight, rc=0 now); then ./go17.sh (1,200, 16, trace). Not started.
   Valid bits: one row base 0x5f597ffe; six rows 0x5f5b5ffe, +downtyped (43) 0x8005f5b5ffe, +gurows (32) 0x8015f5b5ffe, +gurowsq1 (33) 0x8035f5b5ffe. Bit 42 is gone.
   Before it: card_gate wants the comparison log of the three proofs (clunlock/work/opus/same3.log) newer than the failed mega16-p1200 (14:01): repeat the comparison, never touch the file. TRACK allows speed runs only in their track.
4. Start test: tools/start_loop.sh W/b/r39/vj_start_test main/work/holder/mod 10 (inside card.sh; queued by the coordinator as lane-main-start10a).
Open: catalogs not refreshed since mega14/mega15e (needs the trace); VJ_QUEUE_FLUSH off until the coordinator turns it on.
