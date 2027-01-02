# STATE 12-25 evening: ffn_first for k rows
## 12-25 18:58 from plain: @walk, ffn_first with one pass over the weights (commit 54c56242ed771a6f5629ea73aaa285c344dcf5e7, branch hy41/plain-rows, on top of 53148358)
- Switch `@walk` (needs @k and @rsplit). k = 3, 4: vj_hy41_split_first2_walk4 (192 threads, 82 VGPR, 240 groups); k = 2: vj_hy41_split_first2_walk2 (48 VGPR); k = 1 unchanged. The old kernel stays, so both run in one load.
- Modules: /srv/dev-bulk/builds/hy41/plain/ff/b/mod (SHA256SUMS next to them). Build: OUT=... tools/hy41_split_build.sh walk. Code list for k = 4: /srv/dev-bulk/builds/hy41/plain/ff/b/pack-k4-walk.txt (pack-k4-pair.txt with the new name). Needs a new engine build with the gate list of this commit; I only checked the engine's syntax.
- SIMULATED (3d90b9a1ce3b), us a launch: k = 4 25.34 -> 15.66, k = 3 20.38 -> 15.50, k = 2 16.32 -> 14.20. ESTIMATE at k = 4: ffn_first 1366 -> about 845 us a pass (-520; -400 if the cards gain only the simulated microseconds). Refuted below -300, or if a token or best logit bit differs.
- What-ifs, today's kernel, k = 4, base 25.34: level 2 x10 19.75, level 1 x4 23.63, arithmetic half 23.55, card memory x10 24.58, latencies 25.25, local memory 25.31. So level 2: every row read and unpacked the same weights again (34.7 MB, now 18.4).
- Checks: plain/work/walk_cpu.log. Loop: next step CARD, proof plain-first-walk.
- Sites, no change made. Split of the MEASURED stamps in rmc1 (plain/work/site_split.py): waiting for a slower card 21 / 79 / 136 us a pass (site_ffn, cards 0 / 1 / 2) and 41 / 3 / 21 (site_attn); the exchange itself 772 + 782 us.
- For row_age: it counts only passes of @k arms. Plain steps between two entries use up tags too, and the entry clears row 1 of the boxes only, not the lines of rows 4 to 7.

- Lessons: (a) groups x waves must fill whole compute units: 206 groups with 2 places a unit ran in two rounds, 240 groups of 3 waves at 3 waves a SIMD are even; (b) a struct picked with if goes to scratch, pick field by field;
  (c) an asm volatile around cheap addresses keeps them out of the loop's registers; (d) the new form has no single limit: all memory x10 12.9 us instead of 15.7.
- Site idea NOT built: start sending the first half of the columns while the product before still runs. The x8 link needs 7.8 us a site at k = 4 (DERIVED), 622 us a pass. It changes who waits for whom.
- Trial builds w21, w22, w22x, w31, w41, w41x in /srv/dev-bulk/builds/hy41/plain/ff are not needed any more.

# STATE 12-25 14:55, exchange for k = 2 to 4 rows (branch hy41/plain-rows, worktree /srv/dev-bulk/builds/hy41/plain/w-rows)
- @relay (with @k, @lines): cards 0 and 2 each add up one half of the columns in card order and send the sum; card 1 only sends its parts. Kernel vj_hy41_site4_rows64_relay (vj_hy41_site_duo.hip). x8 card 13,312 bytes per row, site and direction instead of 26,624.
  Contains the serial part on all waves. @duo = that part alone, without the relay, for 1 to 4 rows. k = 1 keeps today's form; after 500 passes without a one-row pass it takes the relay form (old lines, tags repeat after 780).
- Trip: 1.1 to 2.0 us, DERIVED from raw clocks of real20/21 (both directions added, last line minus stream time at the MEASURED rates 6.85 and 12.98 GB/s). Fastest first half-group between the x16 cards 1.6 to 1.9 us including its poll.
- Adding step: 0.47 us from lines there to stores issued (SIMULATED), plus a poll of about 0.3.
- Gain ESTIMATE k = 4 398 to 470, k = 3 242 to 314, k = 2 87 to 159 us a pass (tools/hy41_site_link.py), about 95 more for the serial part. NOT calibrated: no k-row site has been timed.
- CPU: work/relay_cpu.log (bits, wait model, address check, merged lists). Card run: relay1-run.sh, not released.
- REFUTED ON PAPER, smaller share for card 1: today 0 us, because the x8 link is full in BOTH directions and what card 1 receives starts when the x16 cards are ready, which would be later. With the relay at best 58 to 106 us a pass.
  Tiles are 64 of 512 columns, so the step is about 1 to 2 us per product and overshoots the best point (0.7 to 1.3 us). It needs another pack, another split of heads and cache, new address checks. Dropped.
- TO CHECK by draft2: row_age counts only passes of @k arms. Plain steps between two entries use up tags too, and the entry clears row 1 of the boxes only, not the lines of rows 4 to 7.

---

# HANDOVER, 12-25: lane ended by order of the coordinator (priority is now drafted decode)

Branch hy41/plain (commit: `git log -1 hy41/plain`). No card run was made for either part.

## plain-site-duo: exchange site on all four waves (keep)
- Switch: arm form `@duo` behind `@lines` (`...+lin+split_r2@card@lines@duo`). Kernel `vj_hy41_site4_send64_duo` (ops/kernels/vj_hy41_site_duo.hip), same arguments and launch size as site4_send64; replaces 79 launches of a step.
- Gain: ESTIMATE about 118 us/step (7838 -> about 7720): 66 sites x 1.17 us + 13 x 3.1 us. DERIVED (simulator 3d90b9a1ce3b): last line to end 4.07 -> 2.90 us, own part 4.56 -> 2.32 us. "2.90" has repeated polls between groups taken out, taken to be a simulator artefact; with them the whole site is 10.8 -> about 8.0-8.2 us. The 66:13 split (MEASURED, real21clocks) is the weakest input.
- Proven on the CPU: 66 simulated sites with real weights (11 places, 3 cards), every byte equal to site4_send64 except k.sync, also after an earlier failure; 4,095,000 launches of both arms pass the address guard, 240 damaged ones refused; fast division equals for all 58.7 M values. Log work/site_duo_cpu.log. An earlier build differed in the last bit on real weights although the random-value test passed: use tools/hy41_site_duo_proof.py, not only hy41_site_sim.py.
- Compile WITHOUT -ffp-contract=off (tools/hy41_ffn_build.sh, entry site4_send64_duo), else not bit-equal.
- Missing before a card run: (1) the engine with @duo has never been compiled (the build never got a heavy.sh slot): `../../heavy.sh ../work/duo_bundle.sh engine`; (2) proof.json was updated after PROVE, so PROVE and CPU of loop.py must be run again; (3) first run one step only, run line to the coordinator first; (4) then base and @duo in one load, bit-equal at short and long context.
- Ready: modules, SHA256SUMS and code lists pack-lin.txt / pack-duo.txt in /srv/dev-bulk/builds/hy41/plain/duo. Use pack-duo.txt for @duo.
- Rows: ONE row only. No loop over rows in the kernel, and the line form (site4_send64, too) is refused for 0, 2, 4, 8 rows, because the peers' lines lie in the place of row 1. For 2 to 4 rows vj_hy41_site4 (without lines) is accepted by the guard. To carry the idea over: own line area per row, then the split over the waves; group memory is 22 KB for one row, so rows must go one after another or into more groups. Not designed, not measured.

## @ram: Engram rows of layer 1 from RAM (keep, off)
- Switch `@ram`, needs `@ahead` (core/hy41_table_ram.hpp). 8.3 GiB RAM, asks for 24 GiB to stay free. Dry time 63 -> 0 us/step, ESTIMATE about 60 us.
- CPU: 128,000 rows equal the source, 3.3 us per step; engine with it compiles (/srv/dev-bulk/builds/hy41/plain/eng). Never run on cards.
- Smaller forms, dry us per step instead of 63 (ESTIMATE from hit rates and the measured read curve): 0.25 GiB code 15 / technical text 32 / golden en 53; 1 GiB 10 / 24 / 51; 2 GiB 8 / 20 / 44. So 1 GiB brings 39-53 us on code and technical text, about 12 on general English. With drafts the tokens are known ahead, so the wait should mostly vanish: not worth building there.

## Site split (13.5 us, 80 launches; clocks MEASURED, parts DERIVED)
Own values 4.3 us; after the lines 4.07 us (sums 1.48, meeting of groups 0.57, serial finish 2.01); launch and end about 2.7; link 1.3-1.8; cold code <= 0.5. Largest part that is not the link after arrival: serial code on one wave. That is what @duo attacks.

---

# Lane plain (branch hy41/plain): the one-token step as a whole

## Account that adds up (MEASURED, synth real24trace, positions 8-27, base of 06:00; without stamps 7834 us on the cards)
| part | us |
|---|---|
| floors (weight bytes of the slowest card / 862 GB/s, DERIVED) | 4029 |
| 604 launches x 1.6 us (stamp and empty launch) | 966 |
| rest, block by block (below) | 3051 |
| a different card is slowest in different blocks, so the sum of the slowest is too large | -213 |
| **sum** | **7833** |
Rest = above floor and launch: sites 992 (attn 438, ffn 484, close 70; plus head site 21), expert gate/up 562, expert down 293, ffn_in = choice 229, ffn_first 170, q_a+kv_a 138, ffn_out 108,
query_norm 102, k_b 82, out 80, engram 68+28+10, values 55, q_b 42, attend 40, other 40.
Not a cause: uneven expert shares (every card reads 512 of 1536 rows of the same 16 experts). Skew between the cards 413 us, 165 of it at the sites.
Card memory stands still during most of the 3051 + 966 us: these stages wait for another card, for a dependency, or for arithmetic.
Later than this trace: +lin -262 (MEASURED), @lines @two -51 to -59 (MEASURED), GuS64 -277 (one card alone, not yet in the step).

## Refuted: loading the next launch's weights into the L2 beside a launch that leaves the memory idle ("@warm")
See TRIALS.md 1.

## State 12-25 11:50 (pause until 13:00, BUDGET.md)
Nothing on the cards, nothing merged, no gain yet. Base for all comparisons: 7837.5 us per new token, 8293 at 1200 (coordinator, MEASURED).
Algebra (core/hy41_ahead.hpp) and kernel (ops/kernels/vj_hy41_ahead_role.hiph) are right; five vectors for all rows are too slow, TRIALS.md 2. No host code, no guard, no cells tested.
The joined kernel vj_hy41_site4_ahead compiles (114 registers, no spill), never run or simulated. It writes the new streams to a SECOND place (streams2): a late group must not read half new ones.
NEXT, form B: the four stream products do not need the site at all. Each card makes them for its OWN third of the rows earlier in the attention half, beside a launch that leaves
the memory idle (lin_qk or values), and sends them long before they are needed. Beside the site only ONE vector, the own partial, over all rows. The shared gate/up goes beside the choice.
Estimate about 7 us a layer, 290 us a step (ESTIMATE, not proved; my last three hand estimates were too good, so forecast first).
Decides it: (a) /srv/dev-bulk/builds/hy41/plain/own.log, five vectors over one card's third, started 11:50; (b) still to write: one vector over all rows with 32 KB group memory, has to stay below about 12 us.
If (b) misses 12 us: drop "ahead" for the FFN (second miss) and take the largest gap of GAPS-REAL.md with another structure.
Disk /srv/dev-bulk: 12 GB free at 11:43.

## 12-25 13:2x, state at hand-back
S1 from my side: launch gap needs PM4 (owner), form B dropped (TRIALS 3), @ram handed to synth (91e7b314, not measured on the cards), engram2 is with decode3. Loop: round 2, next MEASURE.
Sites (1086 us, floor 36, real24-8): looked up only. Already refuted on the cards: early sends/forward (ffn 00:43), ordered joins (synth). Already in: loads before sends, @lines, @site. No untried form of 200 us found, nothing ranked.
Engine with @ram: /srv/dev-bulk/builds/hy41/plain/eng/hy41_engine (never run on the cards).

## 12-25 ffn_out at k = 4: 21 us in the step against 15 alone, and @touch (commit 43e7f523, hy41/plain-rows; not on a card yet)
- Likely cause, NOT proved on a card: activations are no longer in level 2 and are read line by line with scalar loads, each behind the weights already asked for. The shared simulator has no such queue. Private model (work/scalar_queue.patch, SMQ=1): all warm 13.25, shared part cold 15.59, all cold 16.63. This explains 2.3 to 3.4 of the about 4.5 us; the rest is open.
- @touch: vector load of the lines at the start and half way, nobody waits; arguments in one trip. Model 13.28 to 13.68 in all three cases; shared simulator 14.28 -> 13.28. Bits equal, work/touch_cpu.log.
- 250 us a pass is not in reach with this form: 16 groups take 12.4 us, 48 take 13.3 (SIMULATED), so one unit's own arithmetic (about 8.6 us per SIMD) decides, not the bytes. Spread over all 60 units it would still be about 6.9 plus start.
- Refuted in simulation: cold code, prefetch only at the start with a wait (16.2), chains of 12 and 16 (17.1, 18.4), walk form (17.4 at best; source ff/refuted_ffn_out_walk.hip).
- Sites, half of the columns early: design and wait model in draft2/work/INBOX.md; advice: drop. Do not repeat without a card number for the cost of sending at four rows.

## 12-25 expert down, k rows: STOPPED by order, commit bd01a5e8 (hy41/plain-rows): vj_hy41_down_deal_* SIMULATED k = 4 35.1/35.8/34.5 -> 29.1/31.9/28.8 us (IQ4_XS/IQ3_S/IQ3_XXS), about 300 us a pass with the card factor 1.35 (ESTIMATE), also faster at k = 2 and 3; bits NOT checked, no switch, needs kDealPart (3 MB) for part; next step (half the partial sums) unfinished, does not compile: work/down_meet_unfinished.patch.

## Race C, one-row dense, 12-25 19:50
- Handed over: @wide, @even (commit d5c27bbd, INBOX of draft2). Sources of the refuted "shared gate/up beside the choice" stay in the tree without a switch (vj_hy41_split_own, vj_hy41_split_pick_glu).
- Where the rest is (SIMULATED): ffn_first 11.2 us for 6.3 us of bytes, its own rows alone 7.4 to 8.9 us for 2.8 MB (latency); out of the window layers 22.3 for 19.0, nearly all bytes; out of the sparse layers 12.8 for 9.5.
- Tools: /srv/dev-bulk/builds/hy41/plain/ff/{one,lin,lw,nb8,pick_t,share}.py, tools/hy41_lin_sim.py (bits).
- @wide and @even merged (hy41/draft2-h 1e7aa504), run raw2: base | @mix | @mix@wide | @mix@wide@even | base.
- @touch REFUTED on the cards (MEASURED, ram1b, told by the coordinator): 0 to 60 us a pass SLOWER at 2 to 4 rows. So cold activations are not why ffn_out takes longer on the card than in the simulator.
- 19:55 IDEA 4 (ffn_first, out sparse, layer 0 with shorter chains) refuted on the CPU: depth_cpu.log, sources in work/refuted. No form of ffn_first below 10.8 us. Do not try more waves there again without a smaller activation read or fewer registers (41 now; 36 would let one more six-wave group on a unit).
- 20:06 raw2 MEASURED (new tokens, us on the cards, en / code): base+@ram 7493 / 7487, +@mix 7429 / 7429, +@mix@wide 7451 / 7448, +@mix@wide@even 7466 / 7477, base again 7486 / 7495. @wide REFUTED: 20 us SLOWER, forecast was 120 faster. @even REFUTED: 15 to 29 slower, forecast 35 faster. The simulator said 12.7 us for lin_in4, the card needs about 10.8 without stamp: it gives too much card latency, so "latency decides" gains of a single launch are NOT to be trusted. Use it for bits, instruction time and occupancy.
- 20:14 @last handed over, 5baa772a. Tools: ff/wrong.py (damaged cells), tools/hy41_last_sim.py (bits, time), ff/waits.sh ARM.
- 22:28 card skew: 22/21/21 heads, bound 66 us, gate rows to other cards at most 36 expected before cost: dropped. Tool plain/work/skew.py LOG (halves per card).
- 22:39 @head2 not built: head is at its byte floor, see RAW-RACE.

## Exchanges, race C (12-25, base 6c93f196, no build)
- WITHDRAWN: "site_attn of the Engram layers takes 25 us in one old kernel". The stamp adds up TWO launches (launches=2): the site without peers (14.6 at layer 0) + a normal one (about 11).
- Last card to arrive spends (trace5, work/arrive.py): site_ffn window 11.09, sparse without layer 0 11.8-11.9, site_attn 11.4-11.6.
- One @mix site, card 1: launch 1.22 MEASURED | first line out 0.96 MEASURED (@send form) | wire 3.40 DERIVED | trip 1.1-2.0 DERIVED (1.66 fits 11.09) | after the lines 2.90 SIMULATED | last store to stamp 0.95 MEASURED. Without waiting for lines 7.39, so about 3.7 a site, 292 a step, wait for cells (DERIVED).
- Floor: 3.40 + one trip 1.1 = 4.5 a site, 356 us for 79.
- Shard swap: card 1 IS the x8 card (45:00, sorted by bus address; comment core/hy41_layout.hpp:49 "card 2" is wrong). At most 0.8 x 11 = 9 us; lines INTO card 1 still wait for cards 0 and 2.
- Sending from the producer: +forward against +forward_local (same kernels, only the moment of sending differs) 21/48 us a step, MEASURED on synthetic weights with the old site; whole arm lost 106/148; @join +243 to 298.
- Missing trace: @sitelog for vj_hy41_site4_send64_mix (time of the last line on each card, hence the trip).

## Experts, gu_sl_v2 / down_sl_v5 / gu_22_direct16k of decode3 (12-25, against +downsl 794ce78d, eng15 modules): NOT handed over
- SIMULATED at the addresses of the real list (plain/exp: ex.py, ex_gu.py, ex_22d.py, ablate.log), card 0, 41 layers weighted: gate/up v2 -28 us, down v5 -9, together 37 x 0.6 = 22, limit 30. Bits of gate/up equal in all pairs (random weights, no extreme inputs).
- Ablation (IQ3_S, IQ4_XS): what stays is the table copy overlapped with the first weight load (latency at the start of the launch). Tile order 0 to 0.3 us a layer on IQ3_S only. Part stride and 64-byte counters: no effect in the simulator, which may not count what they are for.
- gu_22_direct16k: bits equal, 0.1 to 0.3 us SLOWER than v2 on IQ2_S. Dead.
- Calibration: today's gate/up stamps are about 1.0 us above the simulation, but 4.1 us on IQ4_XS (22.9 against 18.8, layer 30): unexplained, 12 layers, about 49 us. down64 had 105 us simulated and brought nothing.

## Gate/up in IQ4_XS, the 4 us above the simulator (12-25): memory rate of the simulator, no gain
- All 12 layers, all cards, three traces: 22.0 to 23.2 us (plain/work/gu_layers.py). Simulated at real addresses, 3 layers, 3 cards, 2 random choices: 18.7 to 19.2.
- With card memory at 450 bytes a cycle (776 GB/s) instead of 560 (966) the gap is 0.4 to 1.3 us in ALL five formats: 21.63 / 21.70 / 19.96 / 20.36 / 19.01 against stamps 22.75 / 22.05 / 21.28 / 21.52 / 19.91 (card 0). Only IQ4_XS reacts, the others are limited elsewhere.
- `out` shows the same gap: 26.4 against 22.5 (window), 17.6 against 12.9 (layer 5). It fits 450 to 500 in the window layers; layer 5 stays 2.4 above at 450.
- Not excluded by a card: IQ4_XS uses 50 % of the 256-byte places of a 64 KB grid at the start, other formats 99 to 100 % (grid64.py; +4 KB does not change that, +4.25 KB gives 100 %). Even the whole excess over the usual 1.0 is about 33 us, 20 after the factor.
- Scripts: plain/exp ex_bw.py, ex_out.py, ex_pad.py.

## Code cache of the raw step (12-25, base 80898b27), scripts plain/work/icache, lists /srv/dev-bulk/builds/hy41/plain/icache/lists
- Cache eviction REFUTED for `out` and q_a+kv_a: `out` misses all 127 lines in every arm, lin_in4_t all 70 at the same place. A layer has 1016 to 1419 lines, the cache 512. Order and pads: 44509 -> 43619 lines a step at best (2 %).
- `out` +1.75 us, window layers only: the engram2 list gives q8s_one_l16 a SECOND fetch target (5 blocks of 4 KB instead of 3). split measured the cost of tails earlier (0.4 to 0.7 us a tail, synth +1.4 with 2 targets, +2.8 with 4). Likely, not proved.
- ffn_out with nb8_t is +2.4 us a layer (37 layers), the +51 hides four layers moved into engram2; part of it is its tail, 7 blocks instead of 4.
- q_a+kv_a +0.8 to 1.0: NOT explained.
- site4_send64_mix has 8328 B: 136 B less saves one of three blocks in every tail that fetches it.
- COST of raw8-engram2-1t: site_en_mix_t (79 lines), engram_rows_t (21), site_engram_t (152) are no longer fetched ahead. ESTIMATE at split's 56 ns a line, 4 layers: up to 56 us, as much as the 50 us hoped for on `out`. Net gain therefore OPEN; the list is a test of the cause, not a forecast gain.

## Card-memory rate, address translation, channels (12-26, base 465107a2, trace8), scripts plain/work/xlat
- CORRECTION of my own finding "all formats fit 450 bytes a cycle (776 GB/s)": it lumped a fixed cost into the rate. Six geometries of q8s_one (8.4 to 25.1 MB, three cards) fit about 890 GB/s plus 2.3 to 2.7 us a launch above the simulator, 0.95 of it the stamp. Gate/up IQ4_XS agrees (22.0 forecast, 21.9 to 22.2 on the cards).
- TRANSLATION closed. DeepSeek lane measured it (ds41-iq1m/clrule/work/cards/ops4.log): 4 KB and 64 KB pages free, 64 blocks of 2 MiB per read cost 4.6 times, hop over 16 blocks free, over 256 blocks +40 ns a read. Our launches: 2 to 3 blocks a unit (out), 7 to 9 (gate/up). out with 9 or 10 blocks: same time.
- CHANNELS closed. out in 30 window layers at 30 different places: sd 0.10 us a card, best place 0.2 to 0.3 below the mean = 7 us a step. Channel rules of the simulator cost out at most 0.5 us, never the gap.

## Fixed cost per launch (12-26, trace7, trace8, pair1), scripts plain/work/fix
- CORRECTION of the section above: "2.3 to 2.7 us above the simulator, 0.95 of it the stamp" is wrong in its second half. A stamp costs (7617-6888)/479 = 1.52 us in trace8, about 1.7 in trace7. Rest over 320 simulated launches (dram 520): 559 - 320 x stamp = 12 to 73 us a step. Do not add anything per launch to a forecast without stamps.
- Left over by kind, stamp taken off (1.52): down +1.0 to 1.6, in16 +0.7 to 0.9, out +0.4 (window) and +1.0 (sparse), the others about 0 (values below 0). Scalar cache as cause of down: not supported, 0.1 us in the simdev model.
- Gap between two launches 0.80 to 0.96 us MEASURED (flow/work/cards/pair1.log); barrier bit, AGENT acquire and release and 1 to 960 groups change nothing; SYSTEM fences cost +1.0.
- No pair of neighbours is independent (dep.py, layers 5, 6, 11); most launches share nothing with the one after next.

## 12-26 loading time (order of the coordinator)
- Commit 5e928be2 on hy41/plain-rows (base fce36b8d); merges without conflict into hy41/draft2-i 538d343b (checked with merge-tree, the merged tree is NOT built). No new modules, no code lists. Put VJ_HY41_LOAD=fast into the env line of the run script.
- Cause, MEASURED: CPU packing of the experts, about 100 of 139 s in the bench without cards (sign-bit loop of gu64/down64/downsl, 6 ms per expert and card).
- What it does: SSE2 packing; up matrices read ahead with gate; RAM table (@ram) read beside the weights, 3 threads, other drive; draft model to the three cards at once. No cache file needed.
- MEASURED without cards, real weights, today -> fast: next 131.8 -> 279.5 s (see below), en3 130.2 -> 26.8 s, krow4 121.5 -> 35.2 s; draft model 13.4 -> 3.6 s (krow4, file cache state not controlled). Bench alone 138.9 -> 27.3 s.
- The 279.5 s: only 73 s of CPU time, and climb31 was on the cards during it, when quiet.sh freezes our jobs. Most likely that; not repeated.
- Proof, real bytes: every upload of the three scripts, all arms, same place, size and checksum in both ways: next 21279, en3 21291, krow4 22149 uploads (load, step buffers and draft model). Address checks PASS in all six replays. Packers also equal on random bytes: tests/test_hy41_pack_fast.cpp. Not covered by a checksum: the contents of the RAM table (same read code, 3 threads instead of 4).
- NOT measured: any run on cards. ESTIMATE there 30 to 45 s for "loaded". RAM table beside the weights was not tested together (the replay maps the file). RAM: same table as today, filled earlier; about 16 MiB more of buffers (from the code).
- Please review: tools/hy41_engine.cpp (table_soon, draft_to: uploads to different cards from three threads, as the loader already does), core/hy41_loader.hpp stream2. Nothing about waiting between cards changed; nothing is allocated on the cards or loaded as a module at another time than before.
- New lines "STAGE n s: ..." in every log (both ways) show the time per stage from the first card run on.
- WARNING for all replays: tests/hy41_replay_kfd.cpp gives ZEROS for big direct reads. Load times and weight checksums from it mean nothing unless VJ_REAL_READS=1 (new in this commit). VJ_SUMS=PREFIX writes a checksum per upload.
- Withdrawn on the way: "next equal" from the first replays (zeros), and the idea that uploads or idle clocks cost 85 s (came from the same zeros). Loop alignment tested, no effect. Scripts: /srv/dev-bulk/builds/hy41/plain/load/{r.sh,all.sh}, logs r-*.log, sums s-*.

## 12-26 chains that could become one launch with few groups (order after engram3): NOTHING BUILT, best row 42 us after the factor (limit 60)
- Script and numbers: plain/work/chain/chain.py (trace8 MEASURED less 1.5 us a stamp, slowest card per layer; launch list of the base before engram3 and @gate32-0, xlat/t8.dump).
- 11 launches a layer. Launches of 32 groups or fewer: site_attn, site_ffn (12 each), q_a+kv_a (25 to 27). No two of the small ones that wait for results stand next to each other. engram3 had three such in a row plus a product done three times.
- A saved launch is worth the gap 0.88 us; the start of the second part (at most about 1 us, ESTIMATE) is eaten by the meeting (1 us).
- attend+gate > values: SIMULATED 0.8 to 2.2 us a layer (@coreval, draft2), about 70 us, 42 after the factor. Sites behind out / ffn_out: 37 and 33 us, 22 and 20 after; MEASURED as @join +243 to 298 us although no group waited (last group of a tile went on).
- Memory idle in q_a+kv_a: about 5 of 10.9 us (DERIVED, 5.2 MB at 890 GB/s). q_b+k_b weights could use it only in many waiting groups (banned, @next and join64 lost) or in L2 (parked by the owner).
- q_a+kv_a split over the cards: saves 3.9 us, the exchange costs 4.5 at its floor. Refuted, DERIVED.

## 12-26 Prefill sites, form B on paper (one launch, 96 waiting groups). Recommendation: do NOT build
- Places: 48 groups x 2 a launch, 4 waves each. A unit holds 4 of them (61 registers: 4 waves a SIMD; local memory 9.2 KB would allow 7), a card 240. DERIVED. Alone on the card all 96 have a place, in any start order.
- With other launches still on the card: only if they leave less than 96 places does it hang until the time limit. So it needs a barrier before it, the join with out before it is impossible, and exchange and site may never overlap.
- Every wait would need the 0.2 s limit and a status word as in the relay; status words are not read by the sites today, so host and list checks change too.
- What is left to win after A: three starts and ends, about 3 us each (ESTIMATE: norm takes 7 us on the card, 5 simulated, floor 2), 83 sites / 64 rows = about 12 us a token, minus three meetings of 96 groups. Under the line of 30.

## 12-26 14:38 Prefill sites, form A ready for the whole engine (branch hy41/plain-sites, 43db17a8, way 19 sites2, off by default)
- MEASURED trace64a, median us a launch: part 8, mix 66 (44 with 4 mixes, 16 with none), out 15, norm 7. Cause: dependent reads one after another (32 matrix rows, 54 rounds of partial sums, 8 rounds of the summed output behind a branch each, 8 rounds in out), selection ladder in norm.
- New kernels vj_hy41_pre_site_{part,mix,out,norm}_v2, module 4ae7c828. Closing site and site before the head keep today's kernels.
- Lessons: `h ? f[8+i] : f[i]` becomes an indexing ladder (984 selections) as soon as loops are unrolled; two branches help only with a different empty asm at BOTH ends. All rows at once needs 118 registers, over the line of 64.
- Bits on the machine code: 83 of 83 sites, real weights and rows, 3 kinds, 0 differ; sums the other way round are caught. The replay's logits are zeros, it proves lists and addresses only.
- Forecast 50 us a token (40 to 60, DERIVED from the card times). Simulator says 42 us a mix, not used as the forecast.
- Start: plain/work/sites/eng/run_sites.sh sites1920a (coordinator only)

## 12-26 14:55 Way 24 same8 ready (branch hy41/plain-pieces, fd4c2e8f + proof 929d4c54, off by default)
- Eight dense products of the exact way in vj_hy41_pre_diag with the piece lengths of today. No kernel changed, 17 modules byte-equal to engine_v18. k_b stays (diag slower at piece 64: 124 against 115 us).
- Bits on the machine code: layers 0, 1, 11, 17, 20, 30, text rows 64, 63, 31, 1: 264 cases equal; the pieces of full64 are caught in all four places. Planted wrong pieces stop the program.
- Forecast 310 us a token less than sites2 (280 to 345, DERIVED). The numbers 1150 and 840 of loop.py RANK (round 5) are ESTIMATES, not measured.
- What is left in the small ones: several pieces of a sum in one wave, partials kept apart, same bits: at best about 25 us a token (DERIVED from the longer pieces in heads64a and rows64a), under the line of 30. The larger rest is waiting: values window at piece 512 takes 110 us a launch for 37 us of arithmetic a wave (DERIVED), one round of reads in flight every 8 columns.

## 2026-12-26 afternoon: way 24 same8 KEEP, then the adding-up of the pieces (worktree plain/diag2, branch hy41/plain-diag2)
- same1920a (MEASURED): 316.3 / 321.7 us a token less than sites2 (forecast 310), last logits both ways and 195.8 MB of caches bit-equal, 435.8 tok/s steady. Loop round 5 closed.
- Two rounds of reads in flight: NOT built. Fit of 38 probe times and 6 trace times (work/diag2/fit.py, mean error 7.5 %): a round of reads at most 0.7 us, the arithmetic of 8 columns is 0.69 us. My own suggestion before, refuted by the card times.
- The wait is in the last wave: it reads the partial sums of one piece after another, 2 x (pieces + 1) rounds, 0.8 to 1.1 us each (DERIVED, not proven, see the doubt below). vj_hy41_pre_diag_v2 (new module vj_hy41_prefill_diag2) asks for three pieces at once, same order, same bits, 80 registers, no scratch memory.
- Compiler: the 32 store addresses were worked out before the token loop and kept over the adding-up (36 registers spilled); an empty asm on the lane number inside the loop stops that. Four pieces still spill 6 and go over the text limit.
- Gate list: a kernel above 64 registers needs its limit in ops/kernels/hsaco_gates.txt ("NAME tiled 80").
- Ways: 25 sums8 (same8 with v2), 26 sums (Engram kv, index k and layer 0 as well). Probe: tools/hy41_prefill_sums_probe.cpp, build plain/sums1, start diag2/sumsrun.sh.
- Doubt about the forecast (found AFTER the kernel was built; the LOOKUP line of round 6, "nobody joined the reads of diag", was written before the other lanes' trials were searched): split NOTES 332 explains card above simulator by the volume of the partial sums (4.2 us per MB, L2 channels), not by the rounds. The simulator saw the gain of the joined sites (mix 55.5 -> 12.8 us, MEASURED 68 us a token) but gives diag_v2 309.0 -> 308.3 us for qa+gate+kv_a window. So the range is 0 (simulator) to 85 (fit); only the card decides.
- Replay (SIMULATED): the block 22 us a token, 10 of them Engram kv and index k; dense down 38 us a launch slower in v2 (stays). Proof plain-prefill-sums, forecast 22 to 95, middle 55 (ESTIMATE).
- sums64a (MEASURED, card 0): OUT, 27.3 / 31.8 us a token, line 30, bits equal. DEAD END: a third of the rounds in adding up partial sums brings 11 to 13 us a token over eight products. Ways 25/26 of branch hy41/plain-diag2 are NOT merged and never get a number in the release (25 is decode3's, 26 split's).
- Volume of the partial sums: DEAD END as well (work/diag2/volume.py). 70 us a token at 550 B a cycle is the upper bound; the fit is no better with it (held six 2.1 % both ways); diag1 with sums in local memory won 4 to 10 us on kv_a and lost 9 on router.
- One wave with two pieces in order: only the wave that starts at piece 0 may add in registers, the others must store both pieces, or the order of the sums changes. So one stored piece less per tile, at most 10.5 us a token.
- Left over, bits proven, for the next bundle: Engram kv, index k, layer 0 in today's vj_hy41_pre_diag with exact pieces, MEASURED on one card 16.5 / 15.8 us a token (Engram kv 7.3 / 7.4, index k 7.7 / 6.8, layer 0 1.5 / 1.6). List changes: pf::same_rest in branch hy41/plain-diag2.
- OPEN, not a cause: x and weights at the second-level cache are 5 to 6 times the partial sums in the large products; in the fit they cannot be told from the arithmetic.

## 12-26 128 rows with the bits of 64 rows (analysis, no build; base 7c0e84d7; plain/work/rows128)
- Expert tiles, SIMULATED on the machine code of engine_v20, real weights, 7 layers, 3 experts, 8 tokens (tiles.py, n1-n3.log, tiles2.py): IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S give the same bits in tiles of 8, 4, 2, 1, any slot, empty slots. IQ4_XS has TWO groups: 8 = 4 and 2 = 1, but 8 against 2 differs in 80 to 84 % of the values (expert.hip vj_iq4_half_v7: 8 and 4 add all low nibbles, then all high; 2 and 1 take turns).
- So a batch of 128 needs a plan that leaves each token in the group of its own 64 rows, layers 19 to 41 (down IQ4_XS from 19, up from 30, one plan for both).
- My first run of this test had 1e18 and 3e19 among the inputs. They swamp the sums: the control saw nothing in 8 cases. t1-t3.log do not count. Without huge values every control answers.
- tilecost.py, DERIVED: experts 128/64 up 0.752, down 0.854; with that plan 0.809 and 0.905.
- Joined products of same8 gain almost nothing from 128 rows: router+rd+sh_gu 219 us a launch at 64 (trace64a), 415 to 425 at 128 (diag1, other pieces for the router). The old separate form had 0.75 to 0.80.

## 12-26 way 29 rows128 (branch hy41/plain-rows128, a1b85eba on 7c0e84d7; plain/work/rows128)
- 128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows. Piece lengths, latents and tile groups are those of 64 rows; a rest under 128 runs in batches of 64.
- Plans: vj_hy41_pre_plan_mix (layers 1-18), vj_hy41_pre_plan_keep (19-41, IQ4_XS: each token stays in the tile group of its own 64 rows). New module vj_hy41_prefill_rows128, the other 19 byte-equal to engine_v20.
- Bit test layer.py/layers.sh: machine code, real weights, each launch of one batch of 128 against two of 64; exchange separately (object.py with boxes for 128, tests/test_hy41_prefill_relay.cpp sizes).
- Mistakes: the module step was skipped once, so index.txt was missing and the first replay stopped; my "values must vary" control fired on site launches that do not write cur yet.
- Run: eng/run_rows128.sh NAME (coordinator), rule eng/verdict.py, checks eng/check_rows128.sh.

## 12-26 rows1920a KEEP, text ends, way 31, 256 rows
- rows1920a: 1925.7 / 1927.2 us a token against 2286.4 / 2294.4, all bits equal. 128 rows of v13 and v14 were refused because of other sums; this form has the sums of 64 rows.
- Text ends: eng2/run_ends.sh a|b, lengths in ends.sh, rule verdict.py; the engine counts 64 rows behind 128 and fails at zero. Commit 0184371d, engine_rows2.
- Way 31 (128 rows + ways 30 and 26): rows31/layer.py on a trial merge (/srv/dev-bulk/builds/hy41/plain/trial31, no engine): all kernels run as they are, plan_s only for batches of 64.
- Forecast way 31, DERIVED, us a token less than 1926: small launches without plan 28 to 36 (per launch MEASURED small64a: query 35.7 to 14.3, index store 222 to 20, top 16 28 to 8.3; engine/probe 0.885), attend 15 to 41, latents 22 to 30, Engram kv + index k + layer 0 6 to 12.
- Batch size, fit of 64 and 128 rows: t = 1563 to 1585 + 43800 to 46600 / rows. 256 rows about 1745 to 1755. Batch size alone never gets below about 1570 (640 tok/s).
- The simulator pauses while a run of several cards is on (card.py wait_for_cards, up to 900 s). Two of my tests looked hung for that reason; SIM_NOPAUSE stays off.

## 12-26 way 31 rows128all (128 rows with everything of way 26)
Worktree /srv/dev-bulk/builds/hy41/plain/way31, branch hy41/plain-way31, 8c01a729; build plain/engine_way31; scripts work/way31 (engine31.sh, plants31.sh, replay31.sh, replay29.sh, check31.sh, run_way31.sh NAME, run_ends31.sh both|29 NAME).
Order (coordinator): speed run first (exact64, 29, 31; at least 30 us a token in both directions). Ends "both" only after KEEP, else "29". Start at 50 C memory or less. The program cannot read the junction, pauses stay fixed.
Rests 2, 3, 97 behind 128 rows are not run; covered at 64 rows only (ends26a).
Own mistakes: LONG=1 is inherited by heavy.sh inside a build script and leaves one slot only; g_now_way was declared behind set_way in the planting tool.
Way 31 check31 ALL PASS 17:0x, handed over; loop step CPU
12-26 17:xx way 31 KEEP by verdict_b.py (81.6 / 83.0, 541.4 tok/s). verdict.py demanded a line no card log has. LESSON: test a verdict on lines the program printed (real log or replay), never on invented ones; the ends verdict had the same fault ("END N (N tokens)" against "END N of 64"). Work in way31b, branch hy41/plain-way31b, ae26812a; way31 stays at 8c01a729 (ffn, split build on it).

## 12-26 engine_v21, release version of the prefill
/srv/dev-bulk/builds/hy41/prefill/engine_v21 (read-only), branch hy41/prefill-v21, 2cb43c1a, worktree /srv/dev-bulk/builds/hy41/plain/v21, scripts and logs plain/work/v21 (check21.sh, check.log, ready21.ok).
HOW-TO: VJ_LANE=prefill /srv/dev-bulk/builds/hy41/prefill/engine_v21/read.sh PROMPT.i32 NAME   (prints READ with the speed and NEXT 8 TOKENS; --same8 / --exact64 as third word; --dry instead of NAME: no card). Prompt = token numbers of 32 bits, at most 2040.
Default way 31. Everything but --same8, --exact64 and the basic options needs --trial. No card run of this build: modules and lists byte-equal to engine_way31b (ae26812a), so rows-ends31a, rows128all1920a and ends26a count.
Not compared on the cards with the kernels of ways 26 and 31: prompts of 64 tokens and fewer, and positions behind 1920 (CPU lists and replay only).

## 12-26, plain: engine_v21 gets its gap closed on the cards (prompts of 1 to 64 tokens, positions from 1920 on)
- Branch hy41/prefill-v21-ends, bd7de5a1, one commit on 2cb43c1a (engine_v21, unchanged). New only behind --trial: --ends =N, a text of exactly N tokens, 1 to 64. Build plain/engine_v21t, scripts plain/work/v21t.
- Start (coordinator only): plain/work/v21t/run_short.sh rows-short31a. Ten lengths by name: 2040 1985 129 64 63 33 17 3 2 1; exact64 against way 31; verdict_short.py. No speed claim. Stands or falls with check.log (ALL PASS, checked.ok).
- Launch lists without --trial byte-equal to engine_v21; the ten texts of the card run launch the same as engine_v21 does for prompts of these lengths.
- Junk memory: check of lane prefill (b152617e, unchanged) under the unchanged object of engine_v21. Zero words: atomics of the machine code against its table, 99 kernels, no gap.
- False alarm of that check: hc_site +56 is card, tag and can look like the address of the prefill box; SLIDE_K=600 in the stand-in rules it out.
- 12-26 21:40 GAP CLOSED. rows-short31a rc=0, verdict PASS: 10 of 10 lengths (2040 1985 129 64 63 33 17 3 2 1) bit-equal to exact64 (logits, caches, 8 decoded tokens), RAS unchanged, junction 77 C. 21:46: check.sh ALL PASS again with the corrected junk check (1c73f83e) at slide 1 (junk/fixed.sh).
