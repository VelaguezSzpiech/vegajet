# Lane ffn — TAKEOVER 02:00 (Opus), read this first; older rounds below are history

## STATE 10:15. Queue closed, nothing submitted, no process of mine running
1. k-row expert DOWN ready on the CPU for IQ4_XS and IQ3_S (34 of 41 layers): bits equal in 24 cases, barrier check and rounding check PASS (rows/down_check.log), page-cache model changes nothing.
   Simulator, k = 1/2/3/4: IQ4_XS 16.3/27.0/31.3/44.6 us (one-row kernel 16.7), IQ3_S 17.6/24.1/30.6/37.4 (17.6). ESTIMATE. MISSING: IQ3_XXS (layers 1 to 7, check which packed layout the live arm uses), card proof.
   Item 3 of the state below (15 spilled registers) is DONE. Commit 48a3162e says IQ3_S 37.8 us, but its source had cost constant 20 = 42.1 us; both formats use 11 now.
2. List of launches: verify/launches.py, VERIFY-PLAN.md section 0. Step at k = 4 short about 14.1 ms, long about 15.4 ms (ESTIMATE).
3. BLOCKED: reference texts tool and de (no long run before the restart), so the threshold 0.7 to 0.8 is still open; card runs of tile12 and down_rows.
4. NEXT: after the restart the two texts, one call each; IQ3_XXS form of down; gate/up with k rows once balance is done.

## STATE 09:53 (before a possible restart of the PC). Queue closed, nothing submitted, no reference run started
1. WHY k-row ffn_in IS SLOW: FOUND in the model (DERIVED, not yet confirmed on a card): address translation. In the row order a wave reads 64 rows 3264 (Q8) or 6144 (router) bytes apart = 51 or 96 pages of 4 KB per group.
   The simulator has no page cache. Private copy with one per compute unit (rows/tlbrun.sh, /srv/dev-bulk/builds/hy41/ffn/simset/tlb): 40 to 48 entries, 3 cycles per miss -> lane12 60.1 (k=1) and 60.8 (k=4); card 59.7 and 59.2.
   ffn_in one row, ffn_out one row, lane8 and 18 other kernels do not move (below 2 %). 64 entries: too fast; 32 entries: lane8 wrong as well. The 4 KB channels are in the standard model and do not explain it (18 to 20 us).
   CURE: rows of a tile of 64 block by block, [tile][block][row]: vj_hy41_rows_tile12_k1..4, bits equal, k=4 21.9 us with page cache (one row 17.2) = about 64 us per step and further row instead of 130. OPEN: the plain step reads the same weights,
   so its kernel (ffn_early / split_first2, lane split) must read the tiled order too, a change of addresses only, same bits; a second copy does not fit the cards.
2. pick failure: ffn_early has no failure exit and no peer wait; split_pick2 (live) writes experts 0..15, weight 0, valid slots on failure, no exit before a barrier, and its choice gives ids 0..511 also for NaN. Both safe.
3. k-row expert DOWN: vj_hy41_down_rows.hip, _abi.hpp, tools/hy41_down_rows_probe.cpp, rows/down_all.sh NAME builds and simulates, rows/per_launch.py prints times without host clock. Form dsim3: bits equal, k=4 45.1 us IQ4 (one row 16.8), 42.1 IQ3 (19).
   Lessons so far in TRIALS.md. NEXT STEP: committed form spills 15 SGPR in IQ3_S after moving the first barrier before the weight loads; repair, then rows/down_sweep.sh 11 20 30 45 (cost constant, groups end 6 us apart), then the finish (3.5 us).
4. Reference texts 3 and 4: draft_tool cut at position 329 of 420, draft_de never started: BOTH MISSING. After the restart: one text per call, through heavy.sh, above 20 GiB, not beside compiles (verify/ref34.sh has the settings).
5. Then: list of launches of a whole verify step for k = 2 to 4 against the base of 06:00 (8166 us, 122.5 tok/s).

## STATE 06:05: card run rows1 of the k-row dense products: REFUTED as a bundle, four of five hold
- MEASURED (cards/rows1.log, one load, one card, 100 launches, 7 alternating rounds): 735 us per further row for the five products at k = 4; approved claim 194, limit 323. REFUTED. All bits equal, nothing written outside.
- Without ffn_in: attn_in/8 1123 -> 1321, ffn_out 439 -> 610, out 882 -> 1010 us per step = 166 per further row (forecast 135). These three are taken (coordinator 05:58). ffn_in: old rule, 130 per further row, until cured: 296 for the five (DERIVED).
- ffn_in (vj_hy41_rows_lane12): 59.2 to 59.7 us per layer at EVERY k, today's kernel 17.5. Case for the simulator's owner: rows/LANE12-CASE.txt. Cause NOT proven.
- The approved 194 was read from the probe's clock in the simulator, which includes host time. The simulator's own table says 164 (135 without ffn_in): rows/fromjson.py. Always use the table (SUMMARY json), never the probe's lines, for forecasts.
- Card against simulator 8a40d2d72d96 per kernel, base and new: rows/card_vs_sim.txt (script card_vs_sim.py).
- Window gate in the in8 order (coordinator 05:45): an arm of its own, never silent; plain AND verify step together or neither; at most 3 times a one-bit nudge on the six short cases; goes into the next bundle that needs a nudge test, no run of its own.
- pick: both failure exits now leave experts 0..15, weight 0 (8d88e119, 4b76164a; CPU test only); note in the INBOX of synth, split, attn at 05:47. ffn_early does NOT have this fault: no peer wait, no failure exit, its last router group always chooses.

## STATE 05:39: dense products for k = 1..4 rows, built and simulated, no card run
- Branch hy41/ffn-rows in ffn/codepack: ops/kernels/vj_hy41_rows.hip, _abi.hpp, tools/hy41_rows_probe.cpp, 24 lines in hsaco_gates.txt. Not dispatched by the engine.
- Build `../../light.sh ../work/rows/build.sh`, checksums `rows/sums.sh`, probe `../../light.sh ../work/rows/probe.sh`, simulation `rows/sim.sh NAME` (from anywhere), registers rows/regs.py, disassembly rows/dis.sh.
  Real weights and activations: rows/real.py -> /srv/dev-bulk/builds/hy41/ffn/rows/real14.bin, real9.bin.
- Result (ESTIMATE, simulator, rows/sim3.log): 194 us per further row for out, gate, q_a+kv_a(+index_k), ffn_in, ffn_out at k = 4; before 920 by the rule. Bits equal to the one-row kernels everywhere.
- sim1.log is the first form (577 us) and prints MEASURED: that word is the probe's, the run was a SIMULATION. Since then the probe prints FORECAST in the simulator.
- Plan with tables: VERIFY-PLAN.md, sections 1 to 3 and 8.
### READY-CARDS: hy41_rows_probe, for the coordinator's review, NOT submitted
- One card, one load, k = 1..4 for all products, layers 14 and 9: `ITERS=100 /srv/dev-bulk/builds/hy41/ffn/rows/probe /srv/dev-bulk/builds/hy41/ffn/join/mod-next /srv/dev-bulk/builds/hy41/ffn/rows/mod .../real14.bin .../real9.bin`.
- No group waits for another group. One barrier per kernel, full exec mask, not in a loop (rows/barriers.log; its single "vector condition" per q8s kernel is a scalar compare of arguments, equal in all waves).
- Known limits of the probe: every launch reads the same weights again (up to 18.4 MB, larger than the 4 MB L2, so they come from memory); code is warm.

## Barriers of ffn_early / ffn_in, read in the object (answer to coordinator 05:15)
join/mod-next/ffn_early.hsaco, offsets from the kernel start; three waves (192 lanes).
| barrier | can a whole wave skip it? |
|---|---|
| 0xb1c (parts complete) | no: only the entry test lies before it (block < lanes/16, format, units); it is the same for all waves, and its exit is s_endpgm |
| 0xecc, 0xf30 (counter) | no: exec restored just before, branches only on segment number and router_groups (scalar, same in the group) |
| 0xf64, then 0x1854, 0x1c50, 0x1f2c (choice of the 16) | YES, waves 1 and 2, on purpose: `t >= 64 or flag == 0` jumps straight to s_endpgm (0x380C). No later barrier on that path. Wave 0 is then the only wave left |
A wave that has ended is no longer counted by s_barrier (GCN3/Vega ISA text of S_BARRIER, from memory: "waits on only the surviving waves"), so none of the seven can hang.
No path skips a barrier and later meets another one.

## 04:50 STATE: @ahead MEASURED and proven, ready for the best arm
- X@card@site@ahead: new token 8642 us token to token against 9571 and 9802 (@lean), prompt token 8351 against 8558 and 8588, all best logits bit equal. Table in TRIALS.md. @join is refuted, off.
- Engine /srv/dev-bulk/builds/hy41/ffn/join/merged3/hy41_engine 0a64ca5c, modules join/mod-next, pack list of synth's real16, script work/ahead-run.sh.
- Open: 174 us before layer 1 at new tokens. Registered files and pages, keeping the drive awake: together 45 us, not built in. RAM table of often used rows: hardly any hit in new text. Left: table part of layer 1 in RAM (about 8.9 GB, needs a decision on host memory), or read the rows of drafted tokens during the step.

## 04:20 STATE: @next and @ahead approved by the coordinator, card runs open
- Order: `work/ahead-run.sh guard next G1`, `guard ahead G2`, `few next`, `few ahead`, then `speed`. guard = two steps, the second recorded while the first runs, against @lean in the same load. Read status, EXACT, addresses, temperature after each. synth's speed run goes first.
- Engine merged3 (source 77046e69 or later): prints NEW and PROMPT tokens apart, the wait for rows per part (median, worst) and how long a card had nothing left to start.
- FIXED: the loop that waited for Engram rows in @ahead had no time limit if a read never came back; now 2 s, then die() takes the step back.
- Never pass --out in these runs: then steps with new tokens are dumped and not recorded ahead.
- site/site4: old source (before 273978f4) and new give the same memory after every group, 216 cases, work/site-versions.log; the control is found. Card code: 3 branches differ, nothing else.

## NOW: HOST GAP (@next, @ahead), 04:02
- State: branch hy41/ffn-codepack 966d07e9 (contains synth c3229729 with attn's @card). Engine merged2 41aa44d7, modules mod-next, script work/ahead-run.sh. Handed to synth for the run after real17 (its INBOX 04:02).
- MEASURED next_one: one step of @next (engine 2ebc704c, without @card/@join) rc 0, 1701 addresses, recording 17 us between the steps. It is one step: recording WHILE another step runs has not been on the cards, and no speed is measured.
- @card with @ahead: the copy at the head takes only embedding and rope; Engram rows arrive later and are read from host memory. Test: real_arms with the ending @card@ahead.
- Left to do: coordinator checks READY-CARDS below, synth runs @next in pairs, then @ahead with one step first.
- Problem, MEASURED: 370 us per token outside the cards for prompt tokens, 1321 us for NEW tokens (real15best, case a), because 65 table rows are read before the step. The median of the short cases hides that.
- core/kfd_ahead.hpp: next window recorded into free ring slots and the other half of the kernarg slots while the last one runs. Headers stay invalid, write_ptr does not move: nothing can start before the release, no barrier signal is needed. An aborted step takes the recorded one back (die() does it first).
- @next: whole list released after all rows are read. Cards wait for each other as before. @ahead: five parts that end before the Engram layers 1, 11, 21, 31 (idea and io_uring code from hy41/synth-ahead). Both: embedding table in RAM, 376 MiB more.
- The host still picks the token: every Engram row number depends on the new token, so handing it from card to card would save only the embedding.
- CPU proof work/ahead-cpu.log. Positions 0 to 4200 patched = fresh. Address rule only up to 2047 (as in the engine before). Long context with stripes (from 190464) is refused.
- site and site4 also read `failed` once per wave now; same arithmetic instructions, barrier check PASS. New files in builds/hy41/ffn/join/mod-next.

### READY-CARDS (rule 7): @ahead, for the coordinator to check before its first run
A step reaches the cards in five parts. Every part contains the same exchanges on all three cards, so no card waits for something in a part that is not released. CPU model with real lists, last part as late as possible: complete; stopped after 1 to 4 parts: nothing left waiting; one card without its part: the other two end by the 200 ms limit with a status. Log work/ahead-flow.log.

## NOW: site joins (@join), 03:25
- Code: ffn/codepack (branch hy41/ffn-codepack), core/hy41_site_join.hpp. 42 x out+site ffn (vj_hy41_q8s_site8/16), 37 x ffn_out+site attn (vj_hy41_ffn_out_site). 621 -> 543 launches. The matrix part is one function per kernel (q8s_site_publish, out_site_publish), so lane split can replace it.
- Conditions of the coordinator: (a) election and failure flags through readfirstlane; (b) tools/hy41_barrier_check.py: 10 barriers per kernel, none with a partly masked wave, none in a loop. site4 (in use) has 3 leaving branches that are decided per thread; (c) tests/test_hy41_site_join.{cpp,py} (79 pairs, bits equal, lost cell), test_hy41_site_join_flow.py (real lists, 8 slots, lost store, two broken controls found), test_hy41_real_arms (addresses, cached = fresh); (d) first launch of EVERY list sets the counters to zero; (e) proofs/hy41_site_joins: 126 us DERIVED + 145 us ESTIMATE.
- card_gate refuses the proof for a speed run (half of the forecast is an ESTIMATE, DERIVED alone is under 200 us). Do not relabel it.
- join_one rc=0, status 0 (03:28). Start: work/join-run.sh one NAME (one step, status only); ab NAME = paired arms, needs the gate. Build: /srv/dev-bulk/builds/hy41/ffn/join (mod-run, hy41_engine).
- ffn_in and all split reads belong to lane split since 03:25.

Lane ffn now also owns flow's wait-free layer design (flow/work/LAYER.md; do not edit flow, copy into ffn/src). Goal: router + shared expert + sites 3350 -> 660 us per step.

## Split of the block (MEASURED: core/work/trace1.log by work/split_trace.py; shares DERIVED)
| part | us per step (slowest card) | per launch | reading at 881 GB/s | launch ~2.9 us | wait for slowest card |
|---|---|---|---|---|---|
| ffn_in | 1248 | 30.4 | 11.5 MB = 13.0 us (shared gu 3.34, routed_down 5.01, router BF16 3.15) | 2.9 | ~3 % |
| ffn_out | 541 | 13.0 | 6.68 MB = 7.6 us | 2.9 | ~2 % |
| site_ffn / site_attn | 802 / 757 | 17-18 | 0.39 MB = 0.45 us | 2.9 | 5-9 % |
- PCIe per site 2 x 16 KiB: ~2.7 us on x16, 4.8 us on the x8 card (DERIVED). Choice of 16 experts at the end of ffn_in: 5-7 us (kexp, MEASURED 21.7 without, 26.3-28.7 with).
- 660 us = 15.7 us per layer. Replicated reads plus four launches alone are above that: needs split reads AND fewer launches.

## Largest avoidable share: cold code
- MEASURED work/cards/ffn4.log: with data and code swept from the caches a site takes 16.15 us, data only 10.48, warm 9.6. ffn_in +5.0, ffn_out +2.1, expert launches +0.6 to +1.2.
- MEASURED trace1: site_attn of layer 0 has no peers and still takes 17.2 us. So the exchange is not what makes sites slow. "Cold code closed" in STEP4.md only covered GTT vs VRAM placement.
- DERIVED ~750 us per step in this block. tools/hy41_icache.py: 50-58 KB of code per layer, 32 KiB instruction cache, 31927 lines fetched again per step; packing alone does not lower that count.

## Work in progress: worktree ffn/codepack, branch hy41/ffn-codepack (from hy41/core 358bd59e)
- core/kfd_code_pack.hpp + Device::pack_loaded_code: all kernels of an arm in one buffer; finished waves (s_endpgm -> tail) load the next kernels' code into the L2. No arithmetic instruction changes.
- CPU PASS: work/code-pack.log (tests/test_hy41_code_pack.py, 31 real kernels against llvm-objdump). Proof: src/proofs/hy41_code_pack (ESTIMATE 421 us per step).
- Engine: --code-list FILE, cases NAME, NAME@pack, NAME@tail in one load; code now loads before the queues start (crash rule 10); EXACT lines compare best logits bit by bit.
- Binary /srv/dev-bulk/builds/hy41/ffn/codepack/hy41_engine, modules in its mod/ (copy of core's, sums checked), list pack.txt.
- Results (TRIALS.md 03:01 and 03:07; proofs hy41_code_pack, hy41_site_code_lookup): exact in every compared step. @site: -144/-148 us on the cards, whole token -122/-279 us (short). Tails everywhere at 1200 tokens: -192 us on the cards. First proof REFUTED against its 200 us line, second NOT PROVEN (heat guard stopped pack_ab2, long@site missing).
- Do not repeat without the coordinator. Open measurement: long@old against long@site in one load, best inside synth's next combined run.
- Learned: only the sites gain from warm code. ffn_in gains nothing, although ffn4.log showed 5 us between warm and cold. A site is still ~16 us stamped (stamp itself ~1.5-2 us) against 9.6 warm alone; the cause of the rest is unknown.
- flow's wait-free Half B: judge.py books 0 us, at most 566; adds one launch per layer. Not built.
- Next idea: remove the site launches (out_site + attn_site, CPU-proven, up to 79 launches); needs the coordinator's review of their waits.

## Doubts
- core tests/test_hy41_q8s_arm.cpp has only pass 0 and guards parse_switches/fused_arm with `if (pass)`: its "765280 launches 0 differ" seems to have tested the plain arm, not q8s.

---

# Lane ffn, 2026-12-25 — post-restart handoff

Branch hy41/ffn, no push. Read COMMON.md especially CRASH OF 2026-12-25 first. No FFN GPU jobs pending. Only via card.sh after full allocation proof on host per actual device, peer inbox only, first new TP3 program one step + status then stop. VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1. Coordinator merges. Flow owns one/two-launch joined layer, FFN owns all sites, router and shared expert; dsexp experts. No STATUS while OPEN.

## Correct baseline
- Synthetic step8 screened +site4+early MEASURED 12070→11843 us / 42148→41908 us at 1000+, all 132 bit-exact. ONLY these two switches cleared by this comparison. +slice+heads combo at 9871/10695 changed 43/64 tokens respectively and cannot be used as correctness baseline. Real-model pair still needed. Both switches in synth 15e9fd1f or our 447639f5, handoff already sent. Best exact stamped short/long sites 1558/1627 us vs 200, ffn_in 1251/1245 vs 294, ffn_out 478/478 vs 166, all OPEN. Cold code issue closed: proofs/hy41_ffn_fetch/STEP4.md. +forward slower (step5), +units rejected, tp8 both joins rejected, don't repeat. See TRIALS.md.
- site4_stage / site4_plan in core/hy41_site4.hpp packs fn [8][3072][4], 79 peer-ending sites, original openings/closes retained. Extra 29.625 MiB/card for A/B. 948 guarded real pairs bit exact vs original <=2.01e-7 double. early router-first permutation in core/hy41_ffn_early.hpp: 41 replacements. Real guarded BF16/F32 16 cases bit-exact <=1.90e-7. Build and emulator switches in tools/hy41_ffn_build.sh, tests/hy41_ffn_emu_run.hpp.

## Current work: output plus next site, bundle ONLY
- 7db24860 (HIP 896d4437, registry f130b83b), proof hy41_ffn_out_site. core/hy41_out_site.hpp after site4_plan: out_site_pair(out,site,counters,fused), expect 37 same producer layer labels (weights of next layer), outer barriers mandatory, zero 32 B counters/card before each arm. No +forward. vj_hy41_ffn_out_site tiled, 128x128 threads. Before any dispatch use out_site_check on actual descriptors with rank-specific allocations and SynthGuard exact mailbox offsets (nested SiteKA, only tx may be remote). Callback rejects missing/truncated spans, wrong rank and any tx/rx outside intended inbox. This helper is NOT automatically wired in a card tool. No hardware run until synth host integration + CPU proof and status smoke. Sent conditional handoff to synth, flow, attn. DERIVED incremental 99.53 us only vs accepted site4. No standalone job.
- B=/srv/dev-bulk/builds/hy41/ffn/round11. From src ../../light.sh bash ../work/os11.sh and os11cpu.sh. Build registry check11.log, os2.log: 64 VGPR/64 SGPR/20956 LDS/6876 text/no spills. MEASURED real weights all11c.log 37 edges 444 paired cases bit exact <=1.94e-7 vs double. cpu13.log adds failed peer, 18-span omission and planner tests. Replay all13.log: MEM=480M ../../heavy.sh env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 19 ionice -c3 python3 -IB tools/hy41_site4_real.py $B/os_test ../../math/work out-site. Earlier all11b stopped by system crash; no credit. tests/hy41_out_site_emu.hpp is single-rank prefilled peers, not an engine dispatcher. Whole-step CPU needs peer cell setup before elected retries.
- Next: largest gap sites. Avoid all-grid persistent waits (flow/work/LAYER.md), naïve one-row prefetch (proofs/hy41_ffn_site4/FUSION.md) and generic early sends (+forward failed). Explore moving the HC terms independent of the partial into the preceding projection launch, keeping exact sum order and fast native projections. No tuning or solo tiny tests. See corrected prices in 22d00157 proofs/hy41_ffn_out_site/STEP8.md. Cache warming alone worth only 72.68 us across 79 sites; do not test. For a structural split, producer can compute A[8] and folded coefficients [8][3] once per lane (128 KiB scratch/card, layout [32][1024], 32 adjacent lanes coalesced). Stage as extra independent groups of native projection, before the existing barrier, NOT another launch. Consumer must read FP32 intermediates and preserve the original 32-lane sequential reductions; all tx still follow valid local partials. Re-price against step8 exact combined arm; 2.532 us per edge net required over 79 sites or 4.762 us over just 42, after extra reads/writes. Not yet proven or coded.

- Final all13.log PASS rc=0 at 7db24860: 37 sites / 444 exact, 1.94e-7 worst, all negative checks enabled. out_site11.log consolidated. No FFN background job. 22d00157 price correction supersedes old card_gate 204 us for planning.

## Round 2 — quartet CPU candidate, no GPU credit
- Proof 3abff5a6, implementation d18358ff. Keep site4+early as exact baseline. After site4_plan call site_quartet_plan(x) on all 79, same packed weights, addresses and sync, 8 groups x 512 threads. No out_site on same edges. Register vj_hy41_site_quartet tiled and compile vj_hy41_site.hip -DVJ_HY_SITE4 -DVJ_HY_QUARTET using ordinary site flags. SynthGuard must enforce 512 for this symbol only, otherwise identical to site4. Sent to synth/attn/flow. Hardware timing pending, history near zero; no standalone trial. No FFN background tasks. CARD GUARD point 5 applies; never clear a block or change lane.
- From src ../../light.sh bash ../work/quartet.sh quartet site4 site out_site and ../../light.sh bash ../work/quartet-cpu.sh. B=/srv/dev-bulk/builds/hy41/ffn/quartet, run tools/hy41_site4_real.py $B/test ../../math/work through MEM=480M heavy.sh nice/ionice single-thread as above, no out-site arg. all.log PASS 948 exact <=2.01e-7; quartet.log consolidated. Strict and registered HSACO SHA e72074b0a92764df. Merge gate passed. No tuning before TP3 data. Step9 was already queued before this arm, so look for it in later tables.
- Next prioritize largest exact gap from newest TARGETS; moving independent A and fold to the preceding projection remains a different structure if quartet is refuted. Keep current projection untouched in control. dsexp supplied its own switch-local plan to synth for small experts after our warning about global A/B state and mixed layer 15. Do not copy all of hy41_ffn.hpp into synth: synth uses grid 240/23/180 and our defaults are 120/18/120.

## Round 3 — prefold alternate, CPU only, no outstanding FFN jobs
- New exact synthetic baseline synth step9 c7b3a121 ffn+dense+screen+site4+early+q480+engram short/1000+ 11651/41730 us 85.8/24.0 tok/s (32.8/9.2 percent floor). All 132 bit-exact. Sites 1629/1654, input 1255/1253, output 489/484 vs targets 200,294,166. Synth has staged quartet for a future combo; look for actual +quartet at step10 or later; not in step9. No unsupported credit from +slice or +heads. New guard COMMON.md CRASH points 5,6: coordinator alone clears and handles hangs, no lane resets.
- 6b4d5a2e proof, 0432941a + b14ebe5d + 81fbe887 opt-in prefold: move 8x1024 independent HC terms into projection prefix groups then read 128 KiB scratch from the following site. No added dispatch. Exact 79 peer pairs only, NOT compatible with quartet, out_site or forward. Use core/hy41_prefold.hpp prefold_list after site4 mapping with dedicated 128KiB per rank, same barriers. Allocation guard MUST check each restored native Q8/site4 descriptor including exact mailbox offsets and actual dedicated scratch. No GPU clearance. Sent to synth, attn, flow. Price 106.65us vs step8 site4, history zero, only bundled.
- B=/srv/dev-bulk/builds/hy41/ffn/prefold. From src ../../light.sh bash ../work/prefold.sh 8 12 24 site (and EMU=1). prefold-width.sh via light.sh: 10 full ABA grids on real Q8 blocks, worst 1.33e-7 vs double. tests/test_hy41_site4.cpp -DHY41_EMU -DHY41_TEST_PREFOLD link $B/{8,12,24,site}.o plus quartet/site4.o. light.sh single-thread nice 19 ionice -c3 python3 -IB tools/hy41_site4_real.py $B/test ../../math/work prefold: all-light.log 948 exact using prefix-only groups then full site, worst 2.01e-7. tests/test_hy41_prefold_plan.cpp C++20 standalone lists.log. check.log registered builds match hashes; prefold.log consolidated.
- Next compare quartet MRI, not a second local job. Revisit site in input using consumer-specific publication only if a real payload beyond one weight row and no grid spin can be shown. Flow owns the full joined schedule.

## Round 4, supersedes earlier baselines — step10 MEASURED
- REJECT quartet (proof result 3e9caf36). Best exact synthetic ffn+dense+screen+site4+early+q480+engram+grids 11454/41598 us short/1000+, all 132 exact. Quartet adds 11/13 us on top; do not retry. TARGETS sites 1591/1629 vs 200, in 1267/1268 vs 294, out 481/484 vs 166 OPEN. Real first8 core separate arm 10816 us/token whole, short/1200 golden reported PASS. No FFN GPU or CPU tasks left.
- Prefold integrated in synth for later bundle; check latest INBOX and step11, no credit until exact. CPU integration tests/test_hy41_prefold_synth.cpp via TMPDIR=$B ../../light.sh g++ -std=c++20 -O1 -I../../synth/src -I. tests/test_hy41_prefold_synth.cpp -o $B/both and ../../light.sh $B/both (B=/srv/dev-bulk/builds/hy41/ffn/prefold). See both.log. ab545c7f diagnostics helper must keep prefold scratch producer/consumer in same comparison if using rollback. dd852c08 out_site_list merges 37 FFN outputs with sites and checks exact original mailboxes via callback; tests/hy41_out_site_emu.hpp emu_out_site_rank supplies delayed peer send/retry; caller classifies symbol as site. 408 complete lists through synthetic planner. Not actual dispatch clearance. Real os11cpu.sh via light passed sticky and delayed cases, log round11/delayed.log. Sent handoffs.
- 9795c6de fixed12 DISPROVED <40 us, never implement on this evidence. See proofs/hy41_ffn_fixed12/budget.py and NEXT.md: standalone replicated reads already exceed targets, even peer payload needs half hidden. Next look for different producer placement, no repeated +forward or assumed gains from serial fold. Site inside ffn_in remains unresolved. Only coordinator handles CARD GUARD and resets.

## HUNG CARD 01:39, CPU only
- synth/work/cards/step11.log: CARD GUARD refused step11 before admission; no FFN card run. Coordinator handles restart. Active CPU work proof a72efd47, extension of output-site to 42 attention projections. Work/attn-site.sh from src through light, logs as-build{1,2,3}.log, B=/srv/dev-bulk/builds/hy41/ffn/attn-site. CPU harness/host plan still needed.

## HUNG CARD — round 5 restart handoff 01:42
Coordinator says save now. No GPU work. New attn_site proof a72efd47 price 68.04 us bundle only, a7ffc502 + 7a7d09d6 + latest commit. 42 attention projections elect FFN sites, combine with 37 out_site via core/hy41_attn_site.hpp attn_site_list then out_site_list. CPU full schedules PASS 408 lists/32232 combined joins vs synth 0cd187d6, B=/srv/dev-bulk/builds/hy41/ffn/attn-site/lists.log. FIRST after restart: check work/as-build5.log for strict all widths exit 0 and rerun from src ../../light.sh bash ../work/attn-site-cpu.sh (real2.log terminated rc143 after layer1 PASS; need layer30 too). If needed run ../../light.sh bash ../work/attn-site.sh 8 10 11 21 22. Check 8.hsaco identical to round11/os.hsaco. Next register 4 new modules, regenerate gates, emu integration, send to synth only after all PASS. No clearance yet. See TRIALS.

- Update 5751a411: as-build5 rc0 strict all widths and original 8.hsaco identical. Only rerun CPU test after restart, no pending background tasks.

## READY-CARDS — progress evidence only; HUNG CARD hold remains, NOT authorization
- a21440fb tests/test_hy41_site_progress.py; CPU log ffn/work/site-progress.log. PATH=/opt/rocm-6.4.1/llvm/bin:$PATH python3 -IB ../src/tests/test_hy41_site_progress.py /srv/dev-bulk/builds/hy41/ffn/attn-site (from work). Reads the actual five HSACOs. MEASURED metadata 64 VGPR, 38 or 64 SGPR, 20956..28444 LDS, 2/3/6 waves/group, zero spills. DERIVED 180/120 slots on 60 CUs. 128 real groups/rank; only the 16th finisher of each tile can wait, never more than eight per rank, so even nine slots suffice. All producers send before receiving; all successful peer receivers publish local sums before local wait. vj_hy41_cells.hiph:38 limits both waits to 5000000 clock ticks; vj_hy41_site.hip:228,253 set sticky status and exit. CPU progress model PASS 36 TP3 schedules with candidates first and tile-first, full occupancy, 60 and 9 slots, normal and lost peer. Model, not timing or emulation of GPU memory ordering. Coordinator review still required, no card run.
- Coordinator stop 01:41 still in effect; no long builds or tests started. After restart rerun attn-site-cpu.sh, registry + emu integration as in round 5. No FFN tasks left running.

- Round 7 READY-CARDS evidence supplement only: site-progress7.log supersedes site-progress.log, same five hashes. CPU model completes also at 8 slots with true election, rejects a simulated broken schedule where the first group in each tile waits before election and starves producers. Both compiled wait sites show clock reads, 5000000 constant, unsigned compare and following dword store (signature only). HUNG CARD stop remains. No builds or GPU jobs, layer30 replay first after coordinator restart.

- Round 8 HUNG CARD hold unchanged. c3db7729 CPU geometry oracle tests/test_hy41_site_geometry.py, site-geometry.log PASS relative offsets for 5 widths and 40 tiles; not a substitute for real replay or device VA validation. No long builds/tests or card jobs. Next step after restart remains attn-site-cpu.sh.

- Round 9 HUNG CARD hold unchanged. eded0f57 staged the four tiled gate entries and tools/hy41_ffn_build.sh ONLY=attn_site10/11/21/22. Syntax and prebuilt symbol match PASS only. IMPORTANT: generated hsaco_gates.inc now stale; after restart run OUT=$B ../../light.sh tools/hy41_ffn_build.sh gates from src and rebuild modules + relink before any use. Do not launch an old binary. Layer30 real replay and emulator dispatcher still required. No jobs running.

## READY-CARDS — 01:53 restored by coordinator; review of new joins still required
- No FFN GPU jobs or background work. Step11b submitted by synth, read results when available. Proof a72efd47: attn_site 68.04 us, FFN out_site 99.53 us vs existing site4, total 167.57 us ONLY as part of a larger whole-step bundle. Sent to synth for the next available combined test, not standalone. Whole-step status smoke first; user still needs in-step short/long exact.
- eded0f57 gates regenerated and registered 5 modules rebuilt (same hashes as site-progress7.log); emu integration 889bd95b and ffn_emu 99 PASS. Actual lost peer tests 49261809 layers 1 and 30 both PASS; B=/srv/dev-bulk/builds/hy41/ffn/attn-site, lost.log, lean.log, check.log, binding.log, merge-final.log. Summary ffn/work/attn-site.log, progress site-progress7.log. No hardware run for these joins until coordinator reviews rule 7.
- See proofs/hy41_ffn_attn_site/INTEGRATION.md for full integration. SiteBinding per rank (e03e4480) and tests/test_hy41_prefold_synth.cpp with -I../../synth/src -I. (390f1b08), 408 lists, 64464 bound replays. Real CPU from src ../../light.sh bash ../work/attn-site-cpu.sh uses guard release after each case, no heavy.sh required. Existing module build targets are NOT a card program.

## Step11b, 01:55 — supersedes step10
- MEASURED SYNTHETIC TP3 ffn+dense+screen+site4+early+engram+grids+q8exact, 11154/41261 us short/1000+, all 132 byte-identical vs q480. 89.7/24.2 tok/s, 34.2/9.3% ceiling as printed in log. TARGETS sites 1640/1720 vs 200 largest FFN gap, input 1272/1275 vs 294, output 488/490 vs 166, OPEN. +prefold refuted at 76/13 saved, no clean combination with q8exact; do NOT adopt. +iq2 changed 48/60 tokens, rc3. See proofs/hy41_ffn_prefold/STEP11B.md and site-step11b.log.
- 91ff5e16 site4-only dependency and core planner replay tests/test_hy41_site_core.cpp (-I../../core/src -I.), e791e884. 0aa8c74a tests/test_hy41_prefold_synth.cpp --q8exact at synth 997c280f; both pass with mock allocations only. COMMON.md point 8: detached setsid nohup for card jobs.
- 01:59 c73a1093 requires actual packet barrier at SiteBinding::dispatch last argument. binding3.log PASS synth q8exact+grids and q480 each 408 lists/64464 bound/13464 rejected and core planner 60 lists/4740 joins. No actual card VAs. No background jobs. Next: coordinator review before synth integration, check latest baseline, no more serial folding; use same-rank producer+site totals for future forecasts.

## 04:53 Verify step, CPU phase finished: VERIFY-PLAN.md
- k-row step ESTIMATE, short: k = 2/3/4/6/8 11697/14633/17484/23001/28357 us (one row 8642 MEASURED). Accepted drafts of 7 MEASURED on two texts: 2.08 English, 3.05 code.
- Expected gain with length by confidence 0.8: +5 % / +19 % with today's draft step, +20 % / +37 % at 1550 us. k = 8 always is slower than plain decode.
- Engram rows of drafted tokens are known only when the draft ends: the wait before layer 1 stays, once per round.
- Queue test of @ahead at the merged3 source (77046e69): PASS 6000 steps, broken control found (ahead-queue-merged3.log).
- accept_small.py needs a numpy with OpenBLAS: /srv/dev/opt/faster-whisper/bin/python3 -B (2 minutes a text instead of about 30).
