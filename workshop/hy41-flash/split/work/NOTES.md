# HANDOVER 2026-12-25 14:12 (lane ended by the coordinator; owner's priority is drafted decode). Nothing of this has run on a card.
Branch hy41/split. Switches: `down64` (expert down), `gux64` (expert gate/up, all layers but 15), `ready64` (needs both, UNFINISHED).
All in tiles of 64 rows, planned bit-equal: ops/kernels/vj_hy41_down_x64.hip, ABI and packers in vj_hy41_down_x64_abi.hpp.

Gains (SIMULATED, 3d90b9a1ce3b, one card, us a launch, old -> new):
- down64: IQ4_XS 14.27 -> 12.45 (23 layers), IQ3_S 18.27 -> 15.01 (11), IQ3_XXS 18.34 -> 14.76 (7). DERIVED sum -103 us a step. The proof file still says 132 (made before the kernel).
  The IQ3 numbers are from kernel build w2, before the last two edits (v_fma_mix for the rest, readfirstlane at the exit); only IQ4_XS was simulated again after them (w4, same time, 0 bits).
- gux64: IQ4_XS 22.92 -> 20.47, IQ2_S 28.35 -> 25.86, 0 of 8192 bits differ. IQ3_S, IQ3_XXS, IQ2_XXS were never simulated. About -100 us a step is an ESTIMATE from these two formats.
- ready64: down IQ4_XS -> 11.19 with inputs prepared by the host in the probe, 0 bits. The cost of preparing them in gate/up is not simulated.
- Halves ready for gate/up too: no number (the simulation of r4 failed: SGPR spill, module refused).

Proven on the CPU:
- Emulator, real weights, all formats, built 13:46-13:53 after the readfirstlane edit (x64-cpu3.log): 54 comparisons down, 60 gate/up, 0 bits. Later source edits (ready form, halves) were only tested with gate/up IQ2_XXS (12, halves equal those of the host).
- Modules g4/w4 (64-byte arguments): hy41_fp_check and hy41_barrier_check PASS on all 8.
- Lists: 8,190,000 launches inside their allocations for base, gux64, down64, both; waits PASS for both. Done before GuX64Args grew from 64 to 80 bytes.

Open before a card run (order):
1. The last commit (ready64 in arms, guard, engine) was never compiled for the engine. Build engine, tests and ALL modules again from it: build9l.sh, `build9.sh mods` (it still points at x64-g4 and x64-w4; g5 and d5 are the names for the new ones). The engine and modules in split9 are older and have the 64-byte arguments.
2. Lists, waits, fp check, barrier check, emulator (x64.sh cpu / cpugu) again; simulator for all formats (x64var.sh, gu64var.sh, ready2.sh).
3. Packed weights against the file (wgt.sh, arms9.sh weights): NEVER PASSED. First try ended at once with "Terminated" (cause not proven, probably the 700 MiB limit of sim.sh), second try was stopped by me at the handover.
4. expert_order in tools/hy41_engine.cpp reads the matrices again between arms (estimate 100 s): compiled, never executed.
5. proofs/hy41_down_x64/proof.json: cpu_check, simulator, forecast 103 instead of 132; gux64 has no proof yet. Then loop.py split CPU hy41_down_x64. down64 alone is under 200 us, so no card run of its own.

2 to 4 rows: NOT built, the arguments hold one row (one set of ids, wt, a, part, sync, out). The weight order does not depend on rows. Way: groups x rows with part, sync, out per row, or one launch per row one after the other. No gain from sharing weights is known, rows choose their own experts.
With down64/gux64 the experts exist only in tile order: every other kernel that reads them (several rows, prefill) needs this order too.
split_q (bit-equal, -126 us on the cards MEASURED, splitq2_b) excludes lin and is not in the base.

# split: NOTES
Read DESIGN.md first. Branch hy41/split. Build: tools/hy41_split_build.sh (kernels emu lists waits gate), engine: OUT=/srv/dev-bulk/builds/hy41/split tools/hy41_build.sh engine.

## State 2026-12-25 04:10
- Part A: splitq_one (68a83205) ran clean, but 3 of 3 best logits differed. CAUSE FOUND and MEASURED (splitq_bits, built kernels on card 0, real weights, 42 layers): split_norm of the first build
  wrote 448 latent cache values with v_fma_mixlo_f16 (one rounding), query_norm rounds twice (v_mul_f32, then v_cvt_f16_f32). Exactly the 3 values per card predicted beforehand differ
  (layer 8 latent 382 333c->333d, layer 15 latent 314 b9cc->b9cd, layer 28 latent 197 2a26->2a25); q_a, kv_a, index k, gate, normed query are equal.
- Fix in 31c9de90: VJ_OPAQUE before the conversion. tools/hy41_fp_check.py refuses any rounding instruction the reference kernel lacks (refuses the first build, passes the new one).
- CONFIRMED on the cards (splitq_bits3, MEASURED): built kernels identical in all 42 layers; one step of the real model EXACT 0 of 3, 382 dump records with 1591585 values, 0 differ; status fine, junction <= 51 C.
- PARKED after splitq_trace1 (MEASURED, 1045 steps, bits identical): slower, not faster. Per layer, slowest card, stamped, today -> split_q:
  | | tiles launch | query norm | k_b | sum |
  |---|---|---|---|---|
  | window | 29.94 -> 28.58 | 6.43 -> 10.46 | 8.01 -> 9.81 | +4.5 |
  | sparse | 22.07 -> 20.99 | 6.19 -> 10.47 | 7.02 -> 8.64 | +4.8 |
  Why: (1) all tiles start within 0.16 us and each takes the whole launch (22 to 24 us window, 14 to 16 sparse), so the cells leave 1.4 us before split_norm begins. (2) Collecting costs 2.88 us even when all
  peers were 3 us early: first cell seen after 2.24 us, last after 2.88. (3) Cells really awaited take 1.9 to 2.6 us in the median (1->0, 0->1, 1->2, 2->1), 3.5 (2->0), 5.4 (0->2), 6 to 9 at p90; two clocks,
  so a difference between directions is uncertain. The tail is not explained. (4) k_b behind split_norm is slower; cause unknown.
  Forecast with rows of 8 and a faster collecting (DERIVED): best 138 us a step, middle 98, with the measured k_b penalty 25. With +beside not more: the gate that would hide the exchange has left that launch.
- PART B CORRECT (splitr_one, MEASURED 04:34:58, rc 0, build split3 = 3388d404; CARD-LOG shows the HEAD of that moment): EXACT 0 of 3, 382 records with 1,591,585 values identical, 3714 launches inside their allocations, junction <= 50 C. One step only, no speed known.
- Estimate before the trace (ESTIMATE): ffn_in 31.4 us window, 28.0 sparse today (MEASURED, stamped); after: split_first 8 to 10 + split_pick 9 to 11 + 0 to 1.8 behind it = about 315 to 515 us a step. The proof books 121 (DERIVED). Part A's forecast was wrong by 370 us: wait for the trace.
- Floor of collecting (2.24 us to the first cell, 2.88 to the last): the ISA of split_norm waits one after the other for arguments, own values, status word and a barrier before it loads the cells (one per lane, already parallel). split_pick has the same order.
  Fix to try: load the cells first, together with own values and status, check afterwards, poll only what is missing. The share of each wait is not measured.
- splitr_trace1 (MEASURED 04:54, load average 54, one pass per arm): split_r is bit-identical (0 of 3135) and SLOWER: 8970 -> 9686 us on the cards, with clocks 9670. split_r is REFUTED, do not run it for speed.
  Per layer: rows sent 8.0 us after the first group begins (half of them after 6.7) | gap 1.3 | collecting 3.5 to 4.0 | CHOICE 22.7 | then about 8 us for the shared product (DERIVED: stamped pair 38.0 minus split_pick with its start).
  Cause 1: ranking with || and && became branches, 128 local reads one after the other, each with its own wait. Cause 2: launches without barrier bit do NOT overlap on our queue (lane flow had MEASURED it, I had not looked it up).
- split_r2 (switch, off): split_first2 = own rows first, shared gate/up behind them in the SAME launch; split_pick2 = everything asked for in one round trip + vj_hy41_choice512.hiph (512 lanes, no branches, 4 barriers). Two launches a layer. Nothing is loaded in a wave after it has sent (synth 05:20).
  Simulator (ESTIMATE, launch included): split_pick 21.4 -> split_pick2 6.8 us; split_first 7.6, split_first2 11.0; ffn_early 16.55 with AND without its choice, but about 28.5 on the cards: the simulator does not explain 12 us of today's launch.
  Forecast (ESTIMATE): simulated times without launch x 1.3 (ratio measured on split_first and split_pick): 12.3 + 1.3 + 7.2 + 1.3 = 22 us against 28.5 = about 260 us a step. If split_first2 suffers like ffn_early (x 1.8): 27 us = about 50. NOT yet >= 200 for sure.
- Today's arm: a faster choice alone has NO proven gain (simulator: choice hidden behind the reads, router rows start first). vj_hy41_ffn_early_log (form @log without split) measures it: begin and end of every group and of the choice.
- READY-CARDS (review first, new three-card program): folder split4, run.sh NAME one2 = one step X+beside@card against X+beside+split_r2@card. Then NAME trace2 = today | today@log | split_r2@log | split_r2, one step, then 600 positions, about 1 GB of clocks.
  CPU: split/work/split4-cpu.log ALL PASS (tools/hy41_split_check_r2.sh). Evaluate: tools/hy41_split_same.py, tools/hy41_split_r_log.py.
- To report: tools/hy41_barrier_check.py finds 7 barriers under a partly masked exec in ffn_early, the kernel in use today (not mine; it runs without trouble). The measuring copy has the same 7.
- Folder split2 = 31c9de90 (part A corrected). Folder split3 = part B. Do not mix them.

## Part B (split_r): reviewed at a6fdc03d, approved for ONE step after the fix of the failure path (3388d404) and EXACT 0 of part A. Both are there. CPU log: split3-cpu.log (ALL PASS).
| asked for | where shown (all CPU) |
|---|---|
| router logits, u, 16 experts, weights, slots bit-identical, shared product too | test_split_r, layers 1..41, real weights, 3 cards: 318816 values equal; inputs are random numbers scaled by the layer's norm, not real activations |
| ties | 400 made-up sets of logits, 163 with many equal keys, also infinities, against vj_hy41_topk |
| same rounding as today | split_first is the source of ffn_early with the same flags; fp check of both kernels against ffn_early PASS |
| wait ends by limit and status | split_pick: one loop, 0.2 s, status 1; empty boxes, old tag, late card, one flipped bit, earlier failure |
| nothing dangerous after a failure | both exits leave experts 0..15 of the layer, weight 0; test_split_r_fail: 492 cases, then the real expert kernels on them with everything else unmapped; slots of a layer with a shorter stride do fault (control) |
| barriers | hy41_barrier_check.py: 0 partly masked, 0 in a loop, 0 vector branches that decide who leaves |
| schedule | test_split_waits with split_r: 96 steps in all orders, 768 runs with a lost card; the choice and the shared product share the slots in the model |
| no waiting group in a launch of producers | split_first never waits; split_pick is one group. The shared product starts beside it without a barrier and needs nothing from it |
| addresses | test_lists: U+split_r, U+split_q+split_r, +beside+split_q+split_r@gate24-12, the same with @join; 330 damaged launches refused |
Not shown: the bits of the built code on a card or in the simulator, the PCIe order, the speed.

## How part A works
split_q rewrites q8s_in4 and query_norm (core/hy41_split_step.hpp, after q8s_step_patch). Weights stay where they are; tiles of 64 rows, q_a 0..15, kv_a 16..24, index k 25..26.
Tiles per card: window 4/10/11, sparse 7/6/14 (DERIVED from trace1, evens out the attention half). vj_hy41_split_in: stack tiles with 4 records in flight and s_setprio 3, gate tiles with 2.
Both arms fit side by side: no second copy of weights, 36 KiB more inbox per card.

## How part B works
split_r_step_patch (core/hy41_split_step.hpp) turns ffn_early of layers 1..41 into: split_first (own rows of router 168/168/176 and routed_down 520/520/496, 8 rows a group, 86 or 84 groups, sends 3 cells a block)
| split_pick (one group of 512: collects, chooses) + ffn_early with one segment (shared gate/up, 120 groups, no barrier in between). Boxes behind part A's area (kSplitRAt). Needs --router-bf16, refuses without.
The choice: each wave ranks its 64 keys and keeps 16, two waves rank the 128 candidates. ESTIMATE 200 to 600 us per step, depends on the exchange latency; no proof.json yet.

## Addresses and indices left behind by a failed exchange (read 2026-12-25, kernels of the arms)
| written by | followed by | after a failure |
|---|---|---|
| split_pick: slots, ids | expert kernels | was unwritten, fixed |
| vj_hy41_pick (ffn, kBalanced, not in the best arm): slots, ids | expert kernels | UNWRITTEN on both exits, told ffn |
| ffn_in, ffn_early, topk (choice): slots, ids | expert kernels | always written, NaN keys fall back to ids 0..15 |
| index_merge: sel, count | sparse, slice, stripe, beside | written also when late (status 101), missing cells count as no pool |
| index_scan: sel | the same | after its own time limit it goes on with counts of the step before: old, but tiles of this cache; no bounds check in slice, sparse, beside (stripe and stripe_core have one) |
| index_pick: sel | the same | no exit after a failure; reads scores only |
| split_norm, site, site4, hc_site, out_site and attn_site joins, q8s_site, gather, gather_one | numbers only | old numbers, no address |
| head: token id | embedding, host | the host ends the step on the status before it uses the id |
In the best arm (units+iq2) only layer 15 follows slots, all others follow ids * stride of their own matrix. Zeroed slots have inter = 0: the kernels read nothing, so the first step was safe; stale slots were not.

## Open
1. card_gate.py wants 200 us per step together. Part A alone is 180 (DERIVED).
2. +beside: done, both q8s_in4 shapes accepted, @gateW-S sets the early gate tiles. attn proposes 24 window, 16 sparse; to be set from the measured latency.
3. attn's @card (8adbb80a) moves the rotation table to the card, about 2.2 us per layer MEASURED there: use that address in split_norm when synth has it.
4. gate/math_engine carries exchange_us = 13.3 (MEASURED, a site that waits minus one that does not, 16 KB). If split_in's cells are as slow, the exchange is not hidden in sparse layers.
5. The simulator does not know s_setprio (I use a copy of the module with s_nop there) and models v_fma_mixlo_f16 with two roundings, so it cannot show the fault above.

## Why ffn_early takes 28.5 us and not 16.5 (05:30, before trace2 has run)
PREDICTION (DERIVED; assumes: memory changes channel every 4 KB in address order, groups read row by row in step). Evenness over 16 / 32 channels with today's grid (70 + 105 + 66 groups, whole blocks of rows a group):
shared gate/up 0.69 / 0.42, routed_down 0.79 / 0.78, router 0.38 / 0.31. Rows dealt out in turn (group g takes g, g + G, g + 2G ..): 0.86 / 0.85, 0.87 / 0.87, 0.89 / 0.77.
So in the clocks of today@log the ROUTER groups must be the slowest per byte, about twice as slow as routed_down. If all three kinds run at the same rate per byte, this explanation is refuted.

## splitr2_one, splitr2_trace1 (05:27) and the 12 us of ffn_early
MEASURED one2: rc 0, EXACT 0 of 3, 382 records / 1,591,585 values identical. trace2: rc 0, 0 of 1803 in all arms, junction <= 73 C, load average 8.75. 8860 today, 8898 today@log, 8733 split_r2@log, 8732 split_r2 (one pass each: direction only).
MEASURED clocks of today's ffn_early (tools/hy41_ffn_early_log.py): router 3.19, shared 3.10, routed_down 3.13 KB/us a group. My prediction (router slowest because of 4 KB channels) is REFUTED; `deal` (rows in turn, split5, CPU bits equal) has no reason any more: parked, not for the cards.
MEASURED: rows done after 17.4 us, choice begins at 17.1 and takes 10.6, launch ends at 27.7. The choice is a serial tail; the simulator hid it. split_pick2: its choice still takes 8.5 us.
HYPOTHESIS (coordinator and I, independently): cold code, every new 64-byte line one trip to L2. ESTIMATE, private copy of the simulator with fetch=245 cycles a line instead of 0: ffn_early 16.6 -> 24.7, split_pick2 6.8 -> 8.7. Not proved.

## 05:42 Test of "cold code" (build split5, run splitr3_trace3)
FOUND in my own trace2: (1) @site only fetches code of kernels whose list entry names a site, so the choice (both forms) came from card memory, not even from the L2. (2) pack.txt of split4 had 45 kernels for every arm; a longer list than the arm's own kernels cost 170 us a step (lane synth), so the -128 us of split_r2 are against a slowed base: NOT a gain against the best arm.
split_r3 = split_r2 with the ranking as loops of 8 rounds (C512_STEP, vj_hy41_split_pick3): code behind the first barrier 1776 B instead of about 5 KB, same bits.
Arms: list 1 (pack-cold) no fetch, list 2 (pack-fetch) finished waves of split_first2 load the choice into the L2. @hotdata: 240 groups of the choice without clocks before (same data, other code), @hotcode: 240 groups of the timed kernel (code in every instruction cache).
EXPECTED if cold code is the cause: hotcode far below hotdata for split_r2; split_r3 close to its own hotcode. ESTIMATE (simulator, code free): choice about 4.5 us, so NOT 3.

## 05:46 splitr3_trace3: COLD CODE IS PROVED, loops are refuted
MEASURED (own clock of the choice, median us, 14760 launches an arm; rc 0, EXACT 0 of 3 and 0 of 363 in all arms, junction <= 67 C, load average 7.5; one pass each):
| arm | choice | begin -> cells there |
|---|---|---|
| split_r2, code from card memory (as in trace2) | 8.48 | 3.36 |
| split_r2, 240 groups of other code on the same data before | 8.80 | 3.52 |
| split_r2, 240 groups of the same code before (instruction caches full) | 3.52 | 2.08 |
| split_r2, code fetched into the L2 by finished waves of split_first2 | 4.16 | 2.24 |
| split_r3 (loops), code from card memory | 8.32 | 3.20 |
| split_r3, caches full / fetched into the L2 | 7.20 / 7.20 | 2.24 |
Cold code alone (8.80 - 3.52) = 5.3 us a launch. The fetch into the L2 takes 4.3 + 1.1 us of it away with two lines in the code list. Loops need 3.7 us more than straight code once the code is there: split_r3 is REFUTED, drop it.
Step with clocks 8208 -> 7992 us for split_r2 without -> with the fetch (one pass each, not a speed claim).
Today's ffn_early reads 11.5 MB before its choice, so a fetch by the kernel BEFORE it is thrown out of the 4 MB L2 again. Its own finished groups (14 to 16 us) must fetch it. NEXT: tail of ffn_early that points at its own choice code (core/kfd_code_pack.hpp skips self today).

## 05:56 split_self1 (build split6, ee17c1fd): ffn_early fetches its own choice code
MEASURED, one load, two alternating passes of 301 steps, every arm its own code list, base = senders: base 8380 / 8397, "self" in the code list 8256 / 8260, split_r2 with fetch 8042 / 8057 us on the cards. 0 of 903 best logits differ. Choice in ffn_early 10.72 -> 7.04 us (own clock): cold code is about a third of it.
DECISION (coordinator): split_r2 + fetch is the form for the best arm; "self" (core/kfd_code_pack.hpp) stays as a tool.
SIMULATOR: fetch=545 for code from card memory (split_pick2 +5.05 us, MEASURED +5.0 to +5.3), fetch=100 for code in the L2 (+0.65, MEASURED +0.64). 245 is too small by half. ffn_early jumps (16.5 / 21.1 / 16.7 / 16.9 at 0 / 100 / 245 / 545): there the forecast depends on which group finishes last, do not use it for its serial end.
PER LINE: 64 ns (card memory) and 8 ns (L2), for ONE serial group only (82 lines).

## 06:05 Audit of cold code, launches of the step (best-8 for times; pack_ab1, one profile window of 03:01, older arm, for the effect of a fetch INCLUDING the launch's own tail)
| launch | n | lines | MB read | who fetches now | lines x 56 ns | MEASURED tail - pack, us a launch | left, us a step |
|---|---|---|---|---|---|---|---|
| sites | 80 | 94 | 0.4 | out, ffn_out | - | -1.1 to -1.6 | done |
| shared choice | 41 | 82 | 0 | split_first2 | - | -4.3 (splitr3_trace3) | done |
| k_b | 42 | 47 | 2.0 | nobody | 2.6 | -0.92 (against today's placement +0.07) | 0 to 38 |
| q_a+kv_a | 42 | 66 | 5.2 | nobody | 3.7 | -0.6 | 25 to 45 |
| query_norm (1 group) | 42 | 28 | 0 | nobody | 1.6 | 0.02 | 0 to 18 |
| expert_gate/up | 41 | 41 to 45 | 10.3 | nobody | 2.4 | -0.03 | 0 to 18 |
| expert_down | 41 | 36 to 40 | 6.0 | nobody | 2.1 | 0.03 | 0 |
| q_b | 42 | 39 | 5.3 | nobody | 2.2 | 0.04 | 0 |
| values / out / ffn_out | 125 | 35 / 127 / 38 | 2.6 / 15.8 / 6.7 | nobody | - | +0.41 / +0.42 / +0.72 (own tail) | 0 |
| attend+gate | 42 | 232 | 9 to 19 | nobody | - | 0.04 (old form) | at most 35, no room above the reading floor in window layers |
| head_pick, argmax | 2 | 36, 37 | 0 | nobody | 4 a step | - | 4 |
SUM left 45 to 100 us after the cost of the new tails: BELOW 200. Wide launches hide most of their cold code.
A tail costs 0.4 to 0.7 us of the launch that carries it, because its last waves wait for the fetch; synth: +2.8 us with 4 targets, +1.4 with 2. That, not eviction, is the 170 us of the union list: 83 more launches carried a tail. RULE: one target a launch, only for serial ends or few groups.

## 06:10 Part A recalculated (a layer, us)
| | today (best-8) | part A with groups of 8 rows |
|---|---|---|
| q_a+kv_a | 11.3 | 5.6 (ESTIMATE from the clocks of split_first2) |
| query_norm + collecting | 4.0 | 5.7 to 6.2 (collecting 2.24 MEASURED with fetched code) |
| k_b | 5.8 | 5.8 to 6.6 (penalty 1.7 MEASURED before, cause open, part of it may be cold code) |
| sum | 21.0 | 17.1 to 18.4 |
2.6 to 3.9 us x 42 = 110 to 165 us; about 95 if the slow directions decide (0->2 5.4, 2->0 3.5). Middle 130. Needs a new tile grid of split_in: not built.

## 2026-12-25 10:00 STATE (written before a possible restart of the PC). No card job of mine is waiting or running. Submit nothing until the coordinator says so.
**1. 64-byte cells: core/hy41_line.hpp, ops/kernels/vj_hy41_lines.hiph.** 15 values and one check word over all 60 bytes and the tag. Arm form `@line` (contains @send), kernel vj_hy41_site4_line[_log].
- MEASURED on the CPU: tests/test_hy41_line.cpp, 127 million torn lines (parts of 4, 8, 16, 32 bytes) refused; its first version found a real weakness (two changed signs cancelled), repaired with two more multiplications.
- Sites: 36 sites bit-identical to the ones with 16-byte cells, 228 damaged boxes refused (test_hy41_site_line.cpp, also the log copy). Modules: 58 VGPR, no spills, 0 masked barriers; site4_send compiles unchanged. Lists: 7,125,300 launches inside their allocations, cached = fresh, 237 damaged launches refused.
- Lines have boxes of their own (kLineAt): read as a 16-byte cell, an old line would pass its 16-bit check far too easily. Never mix the two formats in one box.
- A site sends 208 lines instead of 256 (-19 % bytes, DERIVED). Gain NOT measured; synth's ESTIMATE is 40 us a step.
- split_r2 stays on 16-byte cells for now: 8 values a group fill one line only half, 64 bytes instead of 48, so no bytes are saved there (DERIVED).
- Still open: the wait test (tests/test_hy41_split_wait.cpp) with @line and split_q, the engine compile.
**2. k_b's penalty in splitq_trace1 (+1.7 to 1.9 us on all cards).** Cold code explains at most 0.9 us (MEASURED tail - pack), its addresses were the same in both arms, so the channel rule does not explain it either. That run had no @card: k_b still read its angles from the host. All launches with a penalty read host inputs, q_b and values (no host reads) had none. LIKELY cause, not proved: host reads; they are gone with @card. Check k_b in the first trace of the new part A.
**3. Part A again: vj_hy41_split_in2 (groups of 8 rows, one line each) and vj_hy41_split_norm2 (one round trip), switch split_q, needs +beside without early gate tiles.** The old split_in and split_norm are deleted (in git before this commit).
- Values: layer 1 (sparse) bit-identical on three cards BEFORE the last change of split_norm2 (addresses chosen without branches). Layer 2, the log copies and the present source are NOT tested yet.
- Modules: 57 and 32 VGPR, no spills, 0 masked barriers, fp check PASS.
**NEXT, in this order** (scripts in split/work, output in /srv/dev-bulk/builds/hy41/line; one layer a call, the emulator needs minutes): (a) a2.sh = values, layer 1 and layer 2, then with `log`; (b) test_lists and test_waits with split_q and @line; (c) forecast of split_probe, SIM_PAR fetch 545 and 100, today against new; (d) engine, code list (split_in2 fetches split_norm2: the engine's filter must allow it); (e) below 200 us with the cells: synth's bundle.

## 2026-12-25 10:50 PART A READY FOR ITS FIRST CARD RUN (needs the coordinator's word)
- After the restart: 6 uncommitted files checked (complete, no NUL bytes), committed 61495b5c; modules rebuilt from source = same checksums.
- ADDRESS PROOF (simulator of 10:06, tools/hy41_strict.hpp): every buffer an object of its own with exact size and a hole behind it, its end on a page end, then its start on a page start; boxes one by one.
  split_in2, split_norm2, site4_line, plain and log copies: rc 0, bit-identical. Last cache row too (positions 1023 and 2047). Counter-test: a buffer 64 bytes shorter gives rc 70 at exactly its end.
  Scripts: work/addr.sh, addr_all.sh; logs addr_final.log, addr_cut.log, addr_ring.log. split_first2 / split_pick2 ran on the cards already.
- Values: 42 layers bit-identical on the emulator (400,128 values); built modules in the simulator for layers 0, 1, 2, 20, 41.
- Sites with lines: synth has its own kernel (@lines, vj_hy41_site4_send64), exact on the cards since real24b. My vj_hy41_site4_line / @line is a DUPLICATE: not to be merged.
- FORECAST (simulator, code from the L2, 100 cycles): first product 12.2 -> 7.2 us, normed query 4.5 -> 5.4 us, so 4.1 us a layer before any wait for the peers. Without the code list 545: 14.1 -> 8.9 and 6.5 -> 8.5.
- Run: work/run_a.sh NAME one, then NAME trace. Build split7, frozen from now on.
- FORECAST WRITTEN BEFORE THE RUN. Today MEASURED (splitr2_trace1, stamped, medians): q_a+kv_a(+index_k) 12.6 to 13.4 us, query_norm 5.44, together 18.4 us a layer. New, ESTIMATE = simulator x the card/simulator ratio of
  the same block today (1.06 and 1.21): 7.7 + 6.5 = 14.2 us, plus 1 to 3 us of waiting for the last line of a peer (links MEASURED 1.9 to 5.4 us, partly hidden behind launch and first loads). Gain 1.2 to 3.2 us a layer = 50 to 135 us a step.
  Refuted if the trace shows 18.4 us or more for the two launches. Below 200 us, so NO speed run of its own: exact + trace here, speed in synth's bundle.
- Arms of run_a.sh checked one by one on the CPU (arms.log): 7,125,300 launches inside their allocations (start + length by arithmetic), 344 damaged ones refused, waits end, lost card ends with status 1.
- 11:03 Code pack test PASS on pack-q and pack-qlog (codepack.log). addr_row.log (last cache row, plain + clock copies) still running in the background, 3 of 8 done, all PASS; the rest is a repeat of cases passed at 10:14 with the same modules.
  An rc 124 in addr logs is the time limit on a loaded PC, no finding.
- READY-CARDS: bash /srv/dev/projects/hy41-flash/split/work/run_a.sh splitq2_one one   (one step, three arms). After it is read and EXACT is 0: run_a.sh splitq2_trace trace. Then the verify step (ffn/work/VERIFY-PLAN.md section 0).

## 2026-12-25 12:00 PART A MEASURED (splitq2_b), merged onto the base of 10:34
Card run splitq2_b (one load, zeros first, then 600 positions with clocks; engine split7, d63088e9). MEASURED:
- Exact: case one all 382 records and best logits equal in both new arms; case long 0 of 1800 best logits differ. rc 0, address check 16434 launches PASS, RAS 0 before and after, 62 / 70 C.
- Step on the cards 8237.1 -> 8111.1 us (-126.0), token to token 8508.7 -> 8374.9 (-133.8), 520 steps each. ONE pass, base ran first; not a paired speed run.
- Own rule (refuted if q_a+kv_a and norm together take 18.4 us a layer or more): median a layer 12.43 + 5.46 = 17.89 -> 8.91 + 5.98 = 14.89 us (from position 10). HOLDS.
  Sum over the step, mean of the cards (work/ab.py): q_a+kv_a 523.5 -> 374.9, norm 229.1 -> 254.0, together -123.7; from position 400: 523.2 -> 373.6, 229.1 -> 252.5, -126.2. Forecast was 50..135.
  k_b did not get slower (304.1 -> 302.6; 315.2 -> 306.6). q_b -17..-19, not explained.
- Waits (work/splitq2_b-waits.txt): slowest card waits 3.6 us a layer on average. The big logs split.log / split_r.log were deleted after that table (disk 96 % full); split_r.log was not evaluated.
Merge 1981b59b + the commit after it: hy41/synth ffb1502c, own @line dropped for @lines, UploadGuard (core 047985a2) for every copy and every fill. core's seed cache code came with the same commit there and is NOT taken.
Build /srv/dev-bulk/builds/hy41/split8 (build8.sh, test8.sh, arms8.sh): split_in2 / split_norm2 are the binaries of the card run. MEASURED on the CPU: 9,172,800 launches of four arms inside their allocations, cached = fresh, 424 damaged refused, lost card ends by time limit, code list of the base arm names the same kernels as attn's pack-lin. The merged ENGINE has NOT run on a card.
**split_q and lin exclude each other** (hy41_arms.hpp refuses both): lin does away with query_norm, the launch in which split_q collects. lin MEASURED -262, split_q -126: today's best arm must stay on lin, split_q alone would make it slower.
### NEXT (after 13:00): split_lin = lin_qk that collects by itself
- Sender: split_in2 as it is, plus the sum of squares of its 8 rows as value 8 of the line (values 8..14 are free), and the line also goes into the card's own box, so all readers address one kind of box.
- Reader: a group of lin_qk has 8 waves and each needs 128 of the 1024 values = 16 lines = exactly 64 lanes x 16 bytes. Wave checks tags (time limit, status), multiplies by qa_norm, adds the sums of squares in the tree order 8, 16, 32 of wsum, puts its two tile sums into group memory BEFORE the barrier that is there already; s after it. Same order of additions as lin, so the target is bit-equal to +lin.
- lin_row: 72 lines kv_a + 16 index_k = 88 <= 128 lanes/4: fits one group. qr (sparse layers) needs all 128 q_a lines too: a second group.
- To check first: which launch reads b.ik beside lin_qk (it must follow it); 4 nh + 1 groups read the same 8 KB uncached: DERIVED about 800 KB a layer, time in the simulator.
- ESTIMATE 60..130 us a step (147 of the sender side MEASURED in the present form, less waiting and reading the lines). Under 200: synth's bundle. Forecast base (+lin) and new with simulator 3d90b9a1ce3b before building the rest.
Then out / routed_up / routed_out, forecast first; then the verify step.

## 2026-12-25 13:58 Race S2, experts in tiles of 64 rows with the SAME BITS (switches down64, gux64)
- Kernel ops/kernels/vj_hy41_down_x64.hip (one source; VJ_X64_GU=1 makes gate/up), ABI with packers and host form in vj_hy41_down_x64_abi.hpp. A lane is a row; the additions follow the old tree, therefore bit-equal and outside the rule for changed sums (GuS64 changes them).
- CPU: 54 + 60 comparisons on real weights, 0 bits differ. Simulator 3d90b9a1ce3b, bits compared in the BUILT code: down 14.27 -> 12.45 (IQ4_XS), 18.27 -> 15.0 (IQ3_S), 18.34 -> 14.76 (IQ3_XXS), sum about -103 us a step; gate/up IQ4_XS 22.92 -> 20.47, others running.
- Tried and worse: one wave a group instead of two (13.32 / 16.27 / 16.15).
- Lessons: (1) DPP code 0x141 is row_half_mirror, 0x129 was wrong and only the simulator with a bit comparison saw it, the emulator did not. (2) Without KEEP() on every piece the compiler leaves all sums open to the end: 48 registers and spills. (3) hy41_fp_check wants the same instruction for the rest of a split (v_fma_mix), hy41_barrier_check wants the way out through readfirstlane.
- Both arms in one load: Loader with ExpertPack.only_down reads the matrices again to the same place (expert_order in tools/hy41_engine.cpp), about 100 s.
- Next form (VJ_X64_READY=1): halves of the inputs ready in memory, read into SGPRs, no readlane (2 of 5 vector instructions a pair). For down the last wave of a gate/up tile can write them, for gate/up split_pick2. Forecast running (ready.sh). Scalar cache on the card: at best 2.4 lines a cycle; gate/up needs 24576 lines a launch = 6.8 us at that rate, down 12288.

## 2026-12-25 15:46 DEAD END: vj_hy41_down_x64_rows (one-pass down in tiles of 64 rows for k rows)
SIMULATED (3d90b9a1ce3b, real layers, recorded routes, 0 differing bits, probe PASS), us a launch, k = 2/3/4, today's vj_hy41_down_rows -> this one:
layer 24 IQ4_XS 27.35/32.18/45.75 -> 28.69/38.04/47.73; layer 12 IQ3_S 24.19/30.90/37.43 -> 29.54/40.85/51.21; layer 5 IQ3_XXS 23.75/32.58/38.02 -> 25.67/33.84/47.83.
Slower in every case with k >= 2. Observed: 3072 groups at k = 4 for 16 k possible experts against 60 now; group memory busy only 5 to 9 %, vector units 45 to 55 %. Cause not isolated. Not for the cards.
Logs: work/rows/down.log (today), dx2.log, dx2-b.log.

## 2026-12-25 19:44 Expert gate/up, several rows (@once) READY; one row: goal 600 refuted
- @once: branch hy41/split-gu, 54483f00, hand-over in draft2/work/INBOX.md, proof hy41-split-gu-once. Tools in work/rows: oncebuild.sh, oncecheck.sh, oncesim3.sh (N=folder), oldsim.sh, why.py, count.py, whatlds.py, onetrace.sh.
- One row: work/rows/one-b.out, onetrace.out. us a launch as is / arithmetic half and local memory x0.66: IQ4_XS 19.13/18.14, IQ3_S 20.84/16.28, IQ2_S 19.91/14.58, IQ2_XXS 18.43/13.32. IQ3_XXS and layer 15 not traced: 809 and 653 use older simulated values and an estimate for them.
- Deleted by me at the 14:20 clean-up, under /srv/dev-bulk/builds/hy41: split4/dump-splitr2_trace1, split4/dump-splitr_trace1, split5/dump-splitr3_trace3, split6/dump-split_self1. The logs above that name them cannot be evaluated again.

## 2026-12-25 20:11 Joined expert launch (+down64+join64) READY, never on a card
- Branch hy41/split-join, proof hy41-split-join, hand-over in draft2/work/INBOX.md, log rows/join-check.log. Tools in rows: joinbuild.sh, joinprobe.sh, joinsim.sh, joincheck.sh, joinarms.sh, hookcheck.sh, fpunion.py. Modules split9/join-hand/mod; full set for lists and waits split9/modk.
- Needs -mllvm -structurizecfg-skip-uniform-regions: without it hy41_barrier_check.py refuses the module (vccnz branch on a constant mask).
- The simulator calculates groups in order of number, so a poll never fails there by itself; waiting shows only in the time. The failure path needs a module with VJ_JOIN_NEED=99, VJ_JOIN_LIMIT=1.
- joinbuild.sh of layer 15 (2218_21) with VGPR=36: spills at 32.

## 2026-12-25 20:40 Forecast of all neighbouring launches (no kernel), table on RAW-RACE.md
- rows/pairs.py LAYER A B joins two live launches of rows/pairdump.sh from their traces: waits follow from the writers of every line read. rows/pairocc.py: a product with the registers and local memory of the site.
- Joining with a site costs places: 114 registers and 22 KB leave 120 groups on the card; ffn_first +2.87, ffn_out +2.77 us a launch, out with 16 waves does not fit at all.
- raw5 (MEASURED) refuted the premise: a launch saved by @last was worth 0.5 us, @next lost 7 us a pair. No pair is worth building unless raw6 shows join64 winning over down64 alone.

## 2026-12-25 23:30 k-row pass
Hand-over in draft2/work/INBOX.md. Tools in split/work/krow: rowdump.cpp (real addresses of a K-row list), ksim.py, ksens.py (what limits a launch), kbuild.sh, final.sh (engine, lists, replay). Loop round 2 stands at CARD for hy41-split-krow. split/src is detached at hy41/split-krow; the branch hy41/split-join is unchanged.

## Merge onto a54e77ac (23:40)
- Branch hy41/split-krow a8ccfcb6 (engine built from 9f0c0e41; the later commit changes one test only). Folder /srv/dev-bulk/builds/hy41/split9/engm, 135 modules. engk untouched. Scripts krow/mbuild.sh, mlists.sh, replay-m.sh, krow2-run.sh (not started).
- @core2 and @trips2 work in the one-row passes of @k. down64/downsl/downsl384 refused with @k: they need the down weights in tiles of 64 rows, vj_hy41_down_rows_* read row by row. engram2 refused with @k. 
- hy41_barrier_check.py also prints FAIL for split_last_t and trips2 (lin_qk_t). Read in the ISA: the masks s[10:11] and s[24:25] there are only 0, -1 or s_cselect -1/0, so all lanes and, given a scalar source, each wave take one way; no barrier partly masked.

## krow1 "an exchange timed out": cause and repair (12-26)
- vj_hy41_rkt_close: put_cell stores 16 bytes in inline assembler, the next instruction wrote into v8, the register of the check word. gfx9 needs one step between (the compiler puts s_nop there behind its own stores, not behind assembler). Second store only: cards 0->2, 1->2, 2->1. Repair 76323063: s_nop in put_cell. Not yet confirmed on a card.
- The simulator cannot see this class: it finishes every instruction before the next. Run tools/hy41_hazard_check.py over every new module (rules data, sgpr, dpp, wait). eng15: 356 of 356 kernels pass.
- tests/test_hy41_rows_wait.cpp: sender = receiver (address, tag, size) and slots for passes over 1 to 4 rows, each switch alone. split9/engk and split9/engm contain the faulty module; use split9/engf.

## krow1b read, @soon for several rows, SPREAD lists (12-26)
- krow1b (MEASURED): 1/2/3/4 rows saved 291/235/726/1088 us (en), 307/226/736/1074 (code) against a forecast of 256/169/298/547. Below forecast only: @in16 at 1 row (1 and 13 us, forecast 56) and at 2 rows (43 slower en, 8 faster code; simulated 97 faster).
- English "before its first launch" 512 to 621 us a round (mean) against 80 (median): one-time building and checking of the lists of every row count, inside the clock, only in the first case of an arm. Not an engine cost per round.
- Code list: the engine drops every target line without a site in it, so only the tails of rows_q8s8 (4 blocks), rows_lane8 (3), rows_q8s16 (2), first2 (3) work. The other double targets of pack-krow16.txt never did anything.
- @soon with @k (4df117e0), lists krow/lists-g.py: pack-krow-sp.txt, pack-krow-wide.txt. ce7da01b: SPREAD lines keep their targets without a site. Folder split9/engg, run krow3-run.sh, replay-g.sh, checks gchecks.sh. Not on a card.
- Code of a k-row launch from card memory in every wave (ffn/work/cold/sim, krow/kcold.sh 4): sum 12467 against 6355 us from level 2 (SIMULATED, parts without sites and experts): far too high against the traces (ffn_out 20.9 MEASURED with stamp, 60 simulated). Not usable as a forecast.
- downsl for k rows: NOT built. DERIVED from x64 against down_rows (SIMULATED) and 1.44 us a launch and row from downsl (MEASURED 59 us / 41): all layers in tiles +15 us at 2 rows, -76 at 3, -30 at 4; tiles only in the 23 IQ4_XS layers +35/-36/+87 = 38 to 43 us a round. Limit was 100.
- Final state: branch hy41/split-krow db4d0317, c8813fde merged. Second list is pack-krow-attn.txt (tails of the expert launches dropped after next1). Replays replay-g-127-1.log (early lists compared) and -0.log (host times) rc=0; replay-g-before-merge.log ended in the PLAIN arm with "Engram rows did not arrive within 2 s": disk busy, replay reads with idle priority; the same arm passed in the two later replays.

## 2026-12-26 05:00 Expert down for 2 to 4 rows in tiles (vj_hy41_down_rt.hip, IQ4_XS only): STOPPED by the v2 rule, forecast only, no switch
- Tools split/work/dt: b.sh (build), new.py (bits + v2 against today's kernel), cause.py/cause2.py (one resource made free), sm.py (scalar latency). Objects split9/dt (c16 = best: 16 waves, 2 steps ahead). Real weights and routes of layer 24, activations seeded; d6476e8ccf61; 0 bits differ at 2, 3, 4 rows.
- Task = distinct expert x tile of 64 rows x 256 columns for ALL its rows, one wave; inputs x/boost and out unchanged, so gate/up of several rows stays; weights in the order of downsl, counters 64 bytes apart, part f32[24][64][2][64].
- SIMULATED us at 2/3/4 rows: today 25.6/28.6/37.7, new 20.3/23.6/28.9; v2 25.6/27.5/34.6 (gain 0/1.1/3.1, below 4). Card memory 13.25/16.75/21.87 -> 13.30/15.78/19.11 MB; level 1 59/74/98 -> 14/17/20 MB.
- Cause in the simulator: with memory free today's kernel still takes 19.0/-/31.9 us, so not bytes. Card against simulator: latency of scalar reads x2.5 gives 12.3 (one row), 32.7/33.9/48.3 against MEASURED 12.6, 29.4/39.7/49.4: a fitted HYPOTHESIS, different routes; new kernel then 21.6/25.4/35.6.
- Open: 70 scalar spills (only between tasks) and 31.6 KB of code, strict gate FAILS (limit 24.5 KB). One step ahead: no spills, but 38 us at 4 rows. 12 waves: 22.8/25.8/30.0. Tile after tile (VJ_RT_TILES) does not compile without scratch.

## 2026-12-26 Second step (order of the coordinator): vj_hy41_down_rt now without spills, strict gate PASS, still forecast only, IQ4_XS only
- `split/work/dt/sw.sh r4 12 2,3,4` inside light.sh; object split9/dt/r4.hsaco. 71 VGPR, 12 waves, 0 spills, 20256 bytes of code. Strict gate, hazard, barrier and fp check PASS. 0 bits differ on recorded, random and equal routes at 2, 3, 4 rows.
- SIMULATED 25.6/28.6/37.7 -> 21.7/25.6/29.3 us; v2 25.0/26.8/33.9. Random routes 21.9/28.2/37.5 -> 20.0/24.7/28.5. All rows the same 16 experts: 19.2/27.4/30.8 -> 19.1/24.2/30.2 (no gain at 2 and 4).
- What removed the spills: the four x16 loads live in s36..s99 only inside inline assembly (compiler limited to 36 scalars, explicit lgkmcnt(0) before the first use); a quarter of a block as the loop; next task and shifts made again where used. As compiler values the loads broke the register file into pieces and were spilled whole. Check after every build: no s36+ outside s_load_dwordx16 and v_dot2.
- One row, same layer, down launch alone (sl1.py): down64 12.43 -> downsl 11.70 us stock, v2 12.12 = its fixed credit for overlapping reads (0.316 us), no work seen. Cards: 59 us a step / 41 = 1.44 us a launch, but that includes the changed gate/up launch.

## 12-26 05:30 @downrt card-ready (9a078e07 on hy41/split-krow, on top of w5 eaeb33fb)
- Expert down of 2 to 4 rows in tiles for all three formats (23 IQ4_XS, 11 IQ3_S, 7 IQ3_XXS layers); SIMULATED at 2/3/4 rows: 25.6/28.6/37.7 -> 21.9/25.6/29.5, 24.0/30.9/37.2 -> 20.6/28.0/32.1, 23.2/33.0/37.1 -> 19.1/21.6/28.8 us. 72 of 72 runs bit equal (recorded, random, identical routes, 0 to 4 experts shared by all rows). No gain, up to 3 % slower, where 0 to 2 experts are shared.
- One load serves both orders: the engine reads the down weights again between arms (8 to 10 s).
- The hidden registers s36..s99 are proven in the strict gate (tools/hy41_hidden_check.py; tests/test_hy41_hidden_check.py plants ten faults). It does not prove that an offset is the meant one: that rests on the bits.
- Two vector-register waivers in hsaco_gates.txt: vj_hy41_down_rt_23 and _21 up to 72 (71 and 70 used).
- Files: split/work/dt/{arms.sh,downrt-run.sh,replay.sh,downrt-check.log,sim-downrt.log,index-rt.txt}, bundle /srv/dev-bulk/builds/hy41/split9/engrt, list k-en3-rt.txt. Not run on a card.
## 12-26 06:25 Expert gate/up at 2 to 4 rows: PARKED after three variants (finish line -8 % at 2 and 4 rows missed)
Data: layer 36 (IQ4_XS; layer 24's gate/up is IQ3_S), recorded routes, all simulated launches SIMULATED d6476e8ccf61, dram 520. Tools split/work/gu: gu.py (WHY=1: limits, ends of wave 0 of each group), b.sh, bo.sh, r.sh, m.sh; logs base, a2why, d, m.
- Repeated today: no weight is read or decoded twice (P = 1..4 in one decode since @once). Only the 1 KiB table is loaded again by each group (from L2, not card memory) and partial sums go through memory. Card memory read 22.6 / 31.6 / 34.8 MB, of it weights 21.7 / 30.1 / 32.6.
- Spread: D x 48 tasks of one group each (1248 / 1728 / 1872 on 768 group places): 1.6 / 2.3 / 2.4 rounds. The one-row form gu_s64_sl has 768 tasks = one round; that is what is missing at several rows, none of its savings. (Its halves for down serve down, not gate/up.)
- Last: groups of the last round (last start 17.6 / 31.7 / 35.2, last end 31.8 / 40.7 / 44.6 us).
- Limits off one at a time, us of 33.1 / 42.1 / 46.0: memory rate -5.7 / -7.0 / -5.8, latency -4.2 / -0.8 / -2.3, arithmetic 0 / -0.9 / -0.9, group start -1.7 / -1.0 / -0.8. Bytes / rate + launch alone = 26.5 / 36.5 / 40.0 us (DERIVED), so -8 % at 4 rows (42.3) would need the memory about 95 % busy.
- Different from down: there each weight was decoded again for each row; here that saving was already taken by @once.
- V1 waves that stay, 60 x 12, 2 or 4 steps ahead (66 / 75 registers): +10 / +29 % and +9 / +34 % at 2 / 4 rows. V2 the same with 960 to 1200 waves, 1 step ahead, list backwards every second round: +10 / +24 % (1200), +21 / +26 % (960). V3 today's kernel, tasks of many and of one row side by side (mix.patch, 1 of 2, 3, 4 from the end): -1.0 / -2.0 / -2.7 % at 2 rows, +0.8 / +0.2 / +0.2 at 3, -1.3 / +1.8 / +1.2 at 4: noise.
- All bits equal except the first build of V2 (scalar banks out of step at an odd number of steps, fixed). Tasks drawn from a counter cannot be forecast: the simulator runs the waves one after the other and the first one takes everything. Not judged, form removed.
- Finer tasks are not possible with equal bits: a superblock of 256 columns is one chain of additions.
## 12-26 Prefill at 128 rows: ranking and one design for the dense products (split/work/prefill128)
- rank.py -> rank.log: 2659 us a token = 376 tok/s DERIVED (sum of single launches, card 0, v7-128-c0 MEASURED x layer counts; exchanges, index, engram, head scaled from v8-b32-speed). Today's launches overlap a little on the card (window layer: list 3163 against 3264 as a sum), so the sum is a bit high.
- Dense products (ten kinds) 906, floor 375, 531 above: largest gap. Experts 707, floor 234, 473 above. attend + values 260, floor 79. Sites 137, floor 11. Exchanges 424, floor 301.
- Cause: inputs go through the scalar cache, one line for 16 tokens of one column; at full arithmetic 3.75 lines a cycle for the card, best MEASURED 2.4 (pq2). Second: about 86 us fixed a launch (pq2's fit, cause unknown).
- Design gemm_diag.hip (kernel vj_hy41_pre_diag): x by vector loads, lane = token, one line a load; weights rotate between 16 lanes by DPP inside the product; accumulator i holds a diagonal; partials in whole lines; up to four products with the same x in one launch, own piece length and format. Same data layout as today, other order of sums. 80 VGPR, no spills, text 19,336 B, dppcheck.py: no DPP read too close.
- SIMULATED d6476e8ccf61, layer 30 real weights, random x, today -> new us, dram 520: qa+gate with kv_a 659 -> 558, routed_down+shared with router 289 -> 263, out 574 -> 437, routed_up 194 -> 146, q_b 199 -> 174, v_b 111 -> 93, shared_down 66 -> 61; k_b slower, stays. relL2 against double 2.1e-7 to 4.1e-7, as today. q_b and v_b numbers are from module e1 (dram 520), j2 at dram 450.
- Saving = card time x (1 - ratio): 138 us a token (5.2 %) at dram 520, 132 (4.97 %) at 450. ON the line, no margin. Window ratios were used for the 12 sparse layers.
- Discarded: gemm_rot.hip (x rotates, lanes = columns): 64 lines a load, address unit full, only as fast as today. Channel conflict as the cause of router 352 and kv_a 241 on the card (simulated 74 and 77): no effect in any channel mapping of the model; cause stays open.
- Not checked: cache rows within one FP16 step (kv_a keeps pieces of 128 columns), layer check, hazards of DPP on the card, real x.
## 12-26 Prefill dense launches: where the fixed part comes from (prefill128/{code.py,fit.py,g11.log})
- No constant per launch: small kernels take 9 to 16 us (turn, gate, act; MEASURED). v10 at 64 rows prints no times per launch; used v5/v6/v7 single launches (64, 128) and v8-b32-speed (32). fit.py's column assignment for v5 88x12, 44x12 is wrong (gate), its errors are 17 % and more: not used for the conclusion.
- Part 1, explained: a wave asks for a column of x only 16 to 32 products ahead and then waits; about 640 cycles a column against 170 of arithmetic. shared_down, 64 rows, one piece of 512 columns, 96 waves: 190 us MEASURED, 181 SIMULATED. New kernel 88 SIMULATED.
- Part 2, card above simulator, grows with the pieces. Same matrix, 64 rows: 1 piece +9 us, 8 pieces +62 to 68 (but also 96 -> 768 waves). 128 rows, 704 to 864 waves: 2 pieces +22 to 49, 24 pieces +165 (kv_a) and +278 (router). Suspect: partial sums, rows 3 KiB apart, and the last wave adding them. Mechanism not proven.
- Cold code: 1 to 3 us a launch SIMULATED (fetch 545). Not idle units: router 768, kv_a 864 waves on 960 places at 128 rows (384 and 432 at 64 rows).
- Card minus simulator, ten launches at 128 rows: 761 us, about 245 us a token (DERIVED, window values for all layers), router and kv_a 144 of it.

## 12-26 08:10 Probe split-prefill-diag: ready, not started
- Start (coordinator only): `/srv/dev/projects/hy41-flash/split/work/prefill128/diag-run.sh diag1 0`. One load, 44 arms, 20 rounds each way, about 5 s of program (ESTIMATE), limit 50 s. Decisions 1 to 3 printed by the probe.
- vj_hy41_pre_diag_lds: 12 waves = 12 pieces of one row range, partials in 24 KiB of local memory 8 tokens at a time, added in the order of the pieces, 8 barriers, none under a partly masked exec. SIMULATED router 80, kv_a 82 us against 74 and 76 today: a gain can only come from what the simulator does not see.
- Replay of the whole program (d6476e8ccf61, times SIMULATED): old / new us: out 576 / 437, shared_down 68 / 63, qa+gate|kv_a 662 / 558, router|rd+shared 291 / 286 (260 in the launch table), shared_down 64 rows 1 piece 183 / 75; router and kv_a with 2 pieces 529 / 206 and 531 / 200.
- relL2 follows the piece length only: 1536 columns 7.0e-7, 512 4.1e-7, 256 3.0e-7, 128 2.2e-7, same in both forms.
- Trap: the kernels wrong on purpose were first built with -ffp-contract=off = 2048 mul + 2048 add instead of 2048 fmac, 106 us instead of 61. The simulator showed it. check.sh now compares the counts.
- The joined attention launch needs 48 MB of scratch at 128 rows.
- CORRECTION: the LOOKUP line of round 3 said that pq2's two-row form had no card run. Wrong: pq2/work/cards/rows2.log, LEARNED.tsv rows2: 865 against 705 us a token, slower on the card.
- Its card fit (10 us per MB of partial sums, waves do not wait for x) and the simulator disagree on our form. fit2.log, us, today / new 256 and 128 / new 512 and 256 / local sums: attention 916 / 1097 / 810 / 524, experts side 500 / 555 / 398 / 241, out 624 / 624 / - / 408. Simulator: attention 662 / 560 / 550 / 640. The run holds all of them.
- Error is judged per matrix: kv_a and router in pieces of 256 columns 2.9e-7 against 2.2e-7 today = "ask", also inside a joined launch.

## 12-26 08:45 diag1 against the simulator (prefill128/learn.py, chan.py; 42 launches with right results, 2 wrong on purpose)
- Today's form, 22 launches: simulator 37 % off on average, always too low (17 to 288 us). Right within 10 %: out at 128, 96 and 64 rows, kv_a with 2 pieces. Wrong most: 24 pieces (router 336 against 76, kv_a 282 against 78).
- New form, 15 launches: 36 % off, too low by 8 to 210 us. Right within 10 %: out, attention 512/512/256, kv_a with 2 pieces. Wrong most: router (FP32) with any number of pieces.
- Local sums, 5 launches: right within 4 % for out and attention, kv_a -21 %; router 82 against 266 also without sums in memory.
- pq2's fit: right within 5 % for today's out and attention, within 7 % for rd+shared+router new 512/256 and router new with 24 pieces. 3 to 10 times too low with 1 or 2 pieces (waiting waves are not in it), 29 to 70 % too high for our out, attention and kv_a (24) new, 33 % for rd+shared+router new 256/128.
- CORRECTION (DERIVED, fitted afterwards on the same launches): card = simulator + 4.2 us x MB partials x 16/channels + 0.24 us x MB weights x (16/channels - 1) + 20 us. channels = how many of the 16 L2 channels (256 bytes each) the 64 lanes of one load reach: today's partials lie 128 x pieces bytes apart, the new form writes whole lines (16). Left-out error 10 % against 37 %. Still wrong: router new with 6 and 12 pieces, router with local sums (27 to 33 % too low).
- The channels as the CAUSE are not proven: it is a fit, and the simulator showed no channel effect in any mapping (note of 12-26 above). The first LEARN line says it too firmly.

## 12-26 08:45 PLAN of the second probe: split-prefill-vals (values, prefill128/vals.hip, vsim.py)
- Same cure possible: YES for values. Same shape as a dense product (64 latent columns x 32 tokens, x = probabilities). The factor of 64 positions goes into the probability, so one set of sums in registers is enough: no running sum in memory, and for the window no pieces at all.
- SIMULATED d6476e8ccf61, today -> new us: window (22 heads, 128 rows) 274 -> 216, sparse at 1920 (11 heads) 521 -> 312 with 4 pieces, 328 with 2. relL2 against double 1.5e-7 -> 4.0e-7 (one chain of 512 to 576 positions; 5.6e-7 with 1024).
- Card today, MEASURED: window 497, sparse 82 (position 0) to 720 (1920). Values together 154 us a token (30 window, 12 sparse layers, DERIVED).
- ESTIMATE with the correction above: window 236 to 266, sparse 380 to 410 = 70 to 79 us a token less. Above the line of 60. decode3's variant (one chunk) alone: 27 by pq2's fit.
- SCORES: only half of the cure fits. q comes by scalar loads, but no sums go through memory. MEASURED 297 window, 524 sparse; arithmetic 141 and 250. ESTIMATE 27 us a token, under the line alone: not in this probe.
- Arms: window today 2 parts, today 1 chunk (decode3), new; sparse at 1920 today 3 parts, new 4, new 2; new window at 64 rows. Forwards and backwards, every result compared with double and with the replay.
- DECISIONS, fixed now: build in if 30 x window saving + 12 x sparse saving / 2, over 128, is 60 us a token or more. If one chunk alone brings 80 us in the window, parts through memory are the cause; within 30, the running sum or the scalar loads.
- Gates: 76 and 72 registers, 0 spills, strict, hazard, DPP and barrier PASS. hy41_fp_check says FAIL v_cvt_f32_f16: that conversion is exact, today's kernel does it inside v_fma_mix_f32. The check was not changed.
- Not built yet: probe program, replay, real cache rows and probabilities.

## 12-26 09:15 Hand-over for engine_v15: branch hy41/split-dense (worktree /srv/dev-bulk/builds/hy41/split9/pw, on bb547aba)
- Module vj_hy41_prefill_dense (own, source of vj_hy41_prefill_gemm and kLimitSource untouched), arm 8 "dense", switch --dense for the verdict, way 9 "all" NOT changed. modcheck.py needs `prefill_dense` in MODULES (recipe FAST), hsaco_gates.txt has the kernel with 80 registers on purpose.
- Scratch: nothing extra. The room of today's values_v2 is larger at 64, 128 and 256 rows; buffers per card 218.0 / 318.5 / 476.3 MiB with and without dense (dry run).
- Rests: a batch always has N rows, a multiple of 32, filled up with filler rows, so there is no second form. --split keeps its cut kernels, a router in BF16 stays in today's launch.
- Pieces at 64 rows (s64.log, SIMULATED us): attention 512/512/256 300, 1024/1024/256 322, 256/256/128 301; out 512 256, 1024 248 (error 1.4 times), 1408 267; rd+shared/router 256/128 144, 512/256 133, 768/384 149; shared_down 4 pieces 36, 2 44, 1 75.
  Taken: as at 128, only rd+shared/router 512/256. shared_down stays at 4 pieces: one piece is only better than one piece of today's form (diag1 211 -> 98), its error is 1.9 times.
- Same bits as today's kernels with the same pieces: bits.log, bits64.log, 0 results differ (SIMULATED, real weights of layer 30).
- rc=5 of the de and tool replays: the stand-in returns only zeros, so the verdict must fail; the --all replays of lane prefill (run15b.log) end the same way.

## 12-26 10:00 Probe split-prefill-rows64: ready, not started (commit e3feec93)
- Start (coordinator only): `/srv/dev/projects/hy41-flash/split/work/prefill128/rows64-run.sh rows64a 0`. One load, 32 arms, 20 rounds each way, limit 50 s (diag1 took 4 s for 44 arms).
- Replaces the arms of the plan of 08:45: also pieces of 192 and 128 positions, the even form of lane pq, 64 rows.
- SIMULATED at 64 rows, us less than today: attention 512/256 153, out 512 129, out 256 134, rd+shared/router 512/256 122, shared_down 128 9. Values window 128 rows: one chunk 12, even 40, new in 5 pieces 76, in 1 piece 61; 64 rows: one chunk 45 SLOWER, even 37, new in 5 pieces 69. Sparse 128 rows: even 183, new in 16 pieces 219.
- Values inside the error rule need pieces of 128 positions (2.05e-7 against 1.51e-7); 1 piece 2.7 times, 192 positions 1.6 times. Then the parts through memory are back: 47 us a token at 128 rows, 40 (window only) at 64, both under the line of 60 (DERIVED).
- Layer check of dense, tool, real weights: PASS at 128 (dflow.log) and 64 rows (f64.log). Piece lengths only; the emulator cannot run the new kernel (lanes one after another).
- Bits at 64 rows: bits64.log names the modules (3359ed45, 49789e1f).
- Deleted: split9/p128/eng/replay-state (775 MB, zeros of my own replays, made again by dengine.sh).

## 12-26 Patch 2 for v15: weighted latents (way 10 "latents", --latents), branch hy41/split-latents on 2bd7d7a6
- rows64a MEASURED: dense at 64 rows out 512, shared_down 128, attention 512/256, experts launch 512 with router 128 (232 us, router 256: 246). Latents in pieces of 128 positions: window 229 -> 157 (64 rows), 506 -> 263 (128), sparse 727 -> 394 (128). Sparse at 64 rows not measured.
- Two commits: pieces of the experts launch; latents. Pieces follow from the positions seen: window at most 5, sparse at most 16 at context 2048. 64-row pieces at positions 0..63: one.
- Module vj_hy41_prefill_vals 18903a08f5d04401, source 267a791f: for both kernels the same instructions as in the module of rows64a (e32e904b), vmod.log. Lane prefill: add prefill_vals to MODULES in modcheck.py (recipe FAST).
- order.log (module hash inside, SIMULATED): the built kernel gives bit by bit the results of run_vals_emu, eight shapes, 64 and 128 rows; a planted error in one column is seen each time. So the layer check judges the kernel's own order, though the kernel itself cannot run in the emulator.
- hy41_fp_check.py is now also in tools/ of hy41/prefill, with a named exception for v_cvt_f32_f16 in these two kernels only.
- The layer check reaches only the first batch: with 64 or 128 rows every group sees one piece of 128. Joins are checked with pieces of 64 positions at 128 rows (LATENT_PIECE=64, emulator only), by order.log and by rows64a.
- Layer check with real weights, 64 rows, 31 of them text, layers 0 1 9 17 20 36 41: dense with 512/128 PASS, latents PASS (lcheck31.log; piece lengths and order, not the built kernels). A run with 63 rows was ended by me at 52 minutes without a result; latents at 128 rows with real weights not started (coordinator, no new work on latents before the load).
- Planted latent error 1 (factor of the next 64 positions) changes nothing in a sparse layer at 64 rows, there is only one factor; caught in all layers at 128 rows (lcheck-small.log).

## 12-26 10:50 FORECAST before the load: latents, 64 rows, positions 0 to 1919 (vfc.py, vfc2.py, vfc.log)
- ONE NUMBER: 46 us a token saved (ESTIMATE; window 26, sparse 20). Simulator over 23 positions, plus the time above the simulator from one-card launches (rows64a, v6-64-c0). Limit stays 30.
- My card formula alone says 23 (0 to 383: 20, MEASURED 19 / 20), so it would mean OUT. I do not follow it: at a full window it gives the new kernel 187 us, rows64a measured 157, and for today's sparse launch at 1984 it gives 291, measured 454. Against my number: the same way gives only 13 for 0 to 383, too little.
- So the load decides between the two: near 46 the formula is wrong for latents, near 23 the one-card times do not carry over to the engine.
- Not run: latents at 128 rows in pieces of 128 in the emulator (time limit, then a script error), at 128 rows only pieces of 64 on the small model, PASS with all five planted errors caught.
- Next gap, 64 rows, DERIVED from one-card launches: q_b, k_b, v_b and routed_up still have today's form: 330 us a token together, arithmetic 88.

## 12-26 q_b, k_b, v_b, routed_up at 64 rows (probe split-prefill-heads64)
- lists.log: sizes the same at positions 0 to 320 and 1920; none of the four can be joined, each waits for the launch before it and has its own x. All fit vj_hy41_pre_diag as built (engine_v15 module 3359ed45), k_b and v_b with 22 and 11 matrices.
- DERIVED today 323 us a token on card 0. Saving: 61 by ratio, 81 by the card formula (unreliable), 39 SIMULATED alone. Line 60. replayh.log: 33 arms, all right against double; same pieces give exactly today's bits.
- Experts, layer 30, 64 rows (xfit.py, fit over 4 task sizes, DERIVED from v7-64-c0): gate+up 976 us = 538 per expert read + 418 per token slot, arithmetic 243; down 469 = 297 + 170, arithmetic 122.
- MEASURED heads64a: allowed forms save 83.8 us a token; by the fastest instead of the median times 81.5. k_b stays as today.

## 12-26 Patch 3: way 14 "products", --products (branch hy41/split-products on 8e63ea38; 13 is exact64 of lane prefill)
- Way 14 = way 8 "dense" AND q_b 256, values 256 window / 128 sparse, routed_up 256 in vj_hy41_pre_diag. Only 64 rows. Module unchanged: 3359ed45. So products minus dense is what the three bring; the verdict takes this one form.
- Layers in the sum of heads64a (30 window, 11 sparse, 40 routed_up): not an oversight. Layer 0 has no experts, so routed_up exists in layers 1 to 41; layer 41 (sparse) in every batch but the last only writes its cache rows (--lean), so its attention and experts are not run. Without --lean (arms dense and products): 30, 12, 41, that is 86.6 us instead of 83.8.
- FORECAST before the load, whole engine, 64 rows, products against dense: 69 us a token less (ESTIMATE). = 86.6 x 0.80, because the dense products gave 276 in the engine against 346 from one-card launches. Half of it or less (under 35) means one-card times do not carry over here.

## 12-26 Latents over 0 to 1919 (coordinator's load, MEASURED): 47.6 / 48.7 us a token saved, rule 30: KEEP; dense there 274 / 276
- Forecast from one-card times 46: right. Card formula 23: wrong. At 0 to 383 it was the other way round (measured 19 / 20, formula 20, one-card times 13). So no method holds for both; for a full window use the one-card times.
- Layer check for the verdict: dense, products and latents together (full64), latents alone, 64 rows, 63 text rows, real weights, planted errors in each of the three: full63.sh, program flowq, branch hy41/split-plants on f02a332b (test file only).

## 2026-12-26 afternoon: latents 1 proofs, attend (way 22), latents in today's order
- MEASURED on the CPU: extra63.log, both proofs for plant latents 1 PASS (0 words differ with one block; layer 17 with 2 blocks caught).
- attend64a (16 tokens a wave everywhere): early 84.9 us a token less, late 29.3: OUT. attend64b (window layers from 512 with 32 tokens a wave): 85 to 86 early, 50 late: BUILD IN.
- attend1920a, way 22 in the engine (0eae4920): 39.8 / 43.1 us a token less than same8, bits equal, KEEP. Ratio engine to probe 0.65. Cause open: tail of a launch that neighbours fill, or clocks under steady load (ESTIMATE).
- The rate of 550 bytes a cycle for level 2 fits attend only. Held-out check: today's latents, window, measured about 175 net; simulator 175 to 181 at 1200, 257 at 550. So NOT a general constant, not reported as a simulator fault.
- A trailing // comment in a one-line template swallowed the recursion: the hazard and FP checks passed on the broken kernel, only the bit comparison caught it. Run the bits before believing the other checks.
- dppcheck.py looks at the first operand only; hy41_hazard_check.py counts.
- vals_same: today's order (block sums from 0, times f, fma into the piece, pieces upwards) with DPP rotation; the piece sum lives in scratch between blocks.

## 2026-12-26 late afternoon: latents64a, bundle (way 26 on way 30)
- latents64a MEASURED: late 53.1 / 50.7, early 13.6 / 14.9 us a token less, 500 results with today's bits: BUILD IN. Sparse at 1856 506 -> 258 us. Forecast was 40 late, 8 early.
- Engine: branch hy41/split-bundle30, 523d4287 on 3c52a8ff (attend + small, way 30). Way 26 bundle = way 30 + latents from position 128 + Engram kv, index k, layer 0. Switches --attsmall and --bundle, also for --ends. Build split10/be, scripts bundle/.
- The merge 3c52a8ff read against both parents: only the engine tool had conflicts, both sides kept, small and attend checks both run.
- plant26.py: planted mistakes by VJ_PLANT26 in a COPY of the source; 35 of 35 caught by their own check, unplanted copies pass both ways.
- FORECAST before the load: way 26 against way 30 33 us a token less (ESTIMATE; latents 35 averaged over 1920 positions + passengers 16, times 0.65; times 0.80 would be 41). Line 30, so close.
- b1167921 (branch hy41/split-bundle, bundle on way 22 alone) is replaced and not to be used.

## 2026-12-26 text ends and stricter checks (hy41/split-bundle30, build split10/be2, scripts ends26/)
- bundle1920a MEASURED: way 30 2163.9 / 2166.8, way 26 2126.7 / 2126.5 us a token, bits equal: both rules met. Way 26 waits for the ends run.
- Hole found by ffn: --ends filled a batch partly at position 64 only, so the new latents (from 128) and vj_hy41_pre_attend_window32 (from 512, ways 22 26 30) never saw one. Now lengths of 128 and more, and a count of the way's own kernels in partly filled batches; zero is a FAIL. Lesson: a test must show that it reached its subject.
- New checks: kWaySwitches (every way's switches a second time), check_counts (every launch name of every layer), flags in check_pieces. Lists of ways 20 22 26 30 and exact64 byte-equal to 523d4287.
- A dry run does not see the start-up list for kernel names (empty weights); only the replay does. Run a short replay before the long ones.
- plants.py: 60 and up had been planted after the checks by mistake (harness, not the check); 23 false BAD, repaired.
- ends26a MEASURED: 22 of 22 lengths bit-equal, ways 30 and 26 approved, 469.3 tok/s is the approved prefill. 81 C junction at PAUSE=12: the next ends runs take PAUSE 14 or more and fewer lengths (coordinator). ends26/endsrun.sh still has 12 and 11 lengths: change both before using it again.

## 12-26 256 rows with the sums of 64 (paper, nothing built; base hy41/plain-way31 8c01a729)
- Room, engine's alloc_model with cut_rows opened for 256 (scratchpad program, not kept): buffers + second input set + boxes 335 -> 538 MiB on card 0, +202. Joint program, context 2048, Q8 draft: 314 MiB of the arena free (504 at 128). CORRECTED 12-26 (room.cpp, room.log; the old "at 1M 128 rows only" came from the default area of 25.65 GiB and forgot caches and probabilities):
  - Area of 31 GiB (cards have 32,752 MiB, 1,008 stay outside for code, queues, boxes 24 + 6 MiB; 31 itself not yet run, 30.44 is): context 2048, 256 rows, Q8 draft: about 5.8 GB free. 256 rows fit up to 190,464 positions (whole caches on every card), about 0.85 GB free there (DERIVED; decode's own context buffers besides caches and rotary table not counted).
  - 1M: decode alone takes 30.05 GiB (stripe1m_end, MEASURED), 0.95 GiB left; the probabilities pre_e alone need 5.5 GiB at 128 and 11 GiB at 256 rows, 2.75 at 64. Today's prefill form fits at 1M with NO number of rows. It is limited to 2,048 positions in the engine anyway.
- Launches a list do not depend on rows. 900 is our own target, 1900 the hard limit.
- LATENTS: the piece length of sparse layers follows from the positions seen, ceil(W/6). Halves of one batch of 128 never differ, of 256 they do: batches from 256, 1024, 1792 (W = 6|7, 18|19, 30|31). Cut there: the first two halves in a launch of their own with their piece length, same kernel with moved pointers.
- check_rows128 compares with one width per batch: for 256 the width must be held against each half.
- Plan: bitmap 4 -> 8 words an expert; readers plan_s, plan_mix, plan_keep (4 words fixed), plan_v2 (general, no keep form). LDS 28,672 of 32,768 bytes. class 2 cap 2048.
- CORRECTION to the exchange paper: a second compute queue HAS been measured (flow, pair1 card 0, pair2 card 2; two processes): total time -47 to -50 % at 30 to 60 waves on card 2, -13.5 % at 60 on card 0, about -4 % at 960. Conclusion unchanged: one batch has nothing independent to run beside the exchange.

## 12-26 way 32 rows256: 256 rows with the sums of 64 (GO of the coordinator; branch hy41/split-rows256, worktree split10/w256, base way 31b ae26812a). Engine NOT built: waits for the approval of way 31
128 rows of v13 and v14 were refused because of other sums; the form in way 29 has the sums of 64 rows, and so has this one.
- Files: ops/kernels/vj_hy41_prefill_rows256.hip (plan_mix256, plan_keep256), core/hy41_prefill_quarters.hpp (check_quarters), engine by rows256/engine32.py (59 places on ae26812a). Relay kernel unchanged (module 46eeb74b, same bytes as engine_rows1).
- Proofs in split/work/rows256: plan256.py (24 made cases, 40 real ones out of trace64b, two plants), quarters.log (144 lists, 270 plants), checks.sh (engine's list checks, 336 lists, 91 plants), gate_bounds (gate, address check, 48 lists too large refused), relay256.log, object.sh, layers.sh list1 list2 (bits/).
- Found by checks.sh: check_attend wanted one launch of the latents a layer and would have stopped way 32 at 256, 1024, 1792. Now the exact number is wanted: 2 in sparse layers there, 1 everywhere else.
- Ends: 14 lengths (7 orders, early and late) do not fit into one load of 180 s: several loads, the verdict script must want all 14.
- Lesson: layer.py read the weights from another lane's folder, which was tidied away while it ran. Now plain/rows128cap/weights.bin, compared byte by byte (cap2.log); told plain in their INBOX to keep it, write there when done.
- Next: way32/GO with the coordinator's words, then way32/engine32.sh mod engine dry replay.
- plain confirmed ae26812a as the final commit of way 31 (KEEP, NOT approved, ends run open); their two points (own count for 256, ends count by plan name) are in ebd88af7.
- Length lists of the ends, for every load: it must also pass the older checks (ENDS COVER, ENDS BEHIND 128). So each load needs "256 128 64 partly" and "256 128 64 64 partly" (early in one load, late in the other) and one partly filled batch below position 512.
- 17:32 way 31 approved, words of the coordinator in way32/GO. Chain way32/go.sh: waits for the bit tests, then proofs.sh, engine, dry, plants32.sh, replay32.sh (go.log). Then: check32.sh and verdict tests on the replay logs still to write, run_way32.sh, run_ends32.sh A B C (coordinator only).
- MISTAKE 17:34: engine32.sh still had plain's build folder as target, 23 modules rewritten there with the same bytes (sums clean, told plain). A script copied from another lane: check its S and O before the first start; the script now refuses other folders.
