# clunlock notes
- LIMITS.md: floors. lut/PROOF.md + lut/lut.hip: column-split sum tables (IQ1_S, Q1_0). lut/dense.hip: Q5_K with activations in SGPRs, planar weights, FP16-denormal decode.
- Build: lut/b.sh OUT [-D flags] (SRC=dense.hip for the dense one). Cards: VJ_LANE=clunlock ../../../card.sh -c 1 NAME -- $PWD/OUT

## State 23:05
- Build pl2 = clunlock/src HEAD (kernels: 1,024 lanes, 32 VGPR for 2 to 6 rows; look-ahead and four column groups for one row). Whole-step jobs: work/q.sh BUILD POS ARM NAME (ARM 1 = tables, 0 = today). Both arms run with VJ_IQ_EXACT=1, log cards/NAME.log. Decide on SPREAD (m=1, 6) and EXACT; then position 1200.
- Proof: src/proofs/iq1-sum-tables (passes gate/merge_gate.py check, 3.87 ms forecast, DERIVED; history of the gate expects less).
- Merges cleanly with clmega, clstep, clkern, clstate, cldraft, staging; conflict with experts in kfd_backend.cpp (they merge it). clmega and clstep hold my commits only up to 441ccc93: they need the newer kernels, nsub in vj_ds41_iq1m_lut_abi.hpp and wg = 1024 in enqueue_lut TOGETHER (one commit).
- The switch is fixed at load: never compare both arms in one process.
- Residency: the Down sum follows task order; VJ_IQ_EXPERT_ORDER=1 of cldraft (9e614483) makes it independent of the slot cache.

## Handover 23:25 (clunlock ended on request; this replaces "State 23:05")
**State.** IQ1_S sum tables are complete behind VJ_IQ_PLANAR=1 (off by default, fixed at load). The whole step with tables has NEVER run: pl1-ab16 stopped because the first process still held the card memory, pl2-on16 and pl2-off16 were refused (no description). No jobs of mine are queued. Build: work/step/pl2, made from the sources of a35b2cc3 (its file "commit" names the parent, because I committed after building; later commits change proofs only).

**Results.** One card, real weights (cards/eng-inline.txt, MEASURED): 43 of 43 cases pass, relL2 up to 2.5e-7. Six rows gate/up 102 us (before 228), Down 65 (before 146), sums included; the "before" values come from earlier lane probes, not from the same run. One row: chain 67 us. Weights bit-equal after the permutation (1.91e9 weights); 315.8 million addresses inside their buffers. Forecast per step, DERIVED: six rows -3.9 ms, one row about -0.2 to -0.3 ms; the gate's history expects -1.35 ms for six rows. Tables off, MEASURED (build pl1, S315, position 16, 41 reps, without VJ_IQ_EXACT): 1 row 15.70 ms [15.49-16.23], 6 rows 40.21 [39.57-40.62].

**Commands.** Submit off and on directly after each other, first 16, then 1200. ab.sh gives both arms the same build, placement (S315, 31.5 GiB) and the exact check; at 1200 it sets the 45 s pause. New log names if a file exists. 41 GiB of RAM must be free.
```
cd /srv/dev/projects/ds41-iq1m/clunlock/work; export VJ_LANE=clunlock
G=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
VJ_DESC="Comparison run: time of one decode step at 16 tokens of context with today's expert weight layout." ../../card.sh -c 0,1,2 -t 300 st16-off -- env ARMS=0 $PWD/ab.sh pl2 16 $PWD/cards/eng-inline.txt $G
VJ_DESC="Checks whether precomputed sums for the expert weights make a decode step at 16 tokens of context faster with exact results." ../../card.sh -c 0,1,2 -t 300 st16-on -- env ARMS=1 $PWD/ab.sh pl2 16 $PWD/cards/eng-inline.txt $G
VJ_DESC="Comparison run: time of one decode step at 1,200 tokens of context with today's expert weight layout." ../../card.sh -c 0,1,2 -t 300 st1200-off -- env ARMS=0 $PWD/ab.sh pl2 1200 $PWD/cards/eng-inline.txt $G
VJ_DESC="Checks whether precomputed sums for the expert weights make a decode step at 1,200 tokens of context faster with exact results." ../../card.sh -c 0,1,2 -t 300 st1200-on -- env ARMS=1 $PWD/ab.sh pl2 1200 $PWD/cards/eng-inline.txt $G
```
**Reading.** `grep -a "ARM\|SPREAD\|EXACT\|parity(\|FAIL\|comparison" cards/st*.log`
- Speed: SPREAD m=1 and m=6, median with p25-p75, on against off. Compare cpu_load too; if it differs much, repeat the pair.
- Exact: every EXACT line ends in PASS and "prefill comparison PASS". At 1200 only the widest step is checked. If the off arm fails EXACT as well, the tables are not the cause.
- Keep if exact and faster at both positions. Refuted if six rows save less than 1.5 ms (refuted_if in proof.json), the exact check fails or the gate reports spills.
- "VRAM not drained: stop" (rc 7) or a RAM message (rc 3): nothing was measured, submit again.

**Merge for clmega.** All of iq1m/clunlock up to 954b6edb (clmega and clstep had 441ccc93). a35b2cc3 changes kernel flags, launch width (wg 1024) and column groups together: take it whole and rebuild the kernels. The merge check found no text conflict with clmega, clstep, clkern, clstate, cldraft, staging (23:00); experts conflicts in kfd_backend.cpp. Keep 82fdb038 of clmega. Because the switch is fixed at load it cannot be an arm inside one process.

**Open.** Q1_0 tables: lane experts (f369d28e, VJ_IQ_PLANAR_Q1=1). Loader of clload: not merged here. The residency order (VJ_IQ_EXPERT_ORDER=1, cldraft) should also cover the table path; read from the code, not tested. Next ideas: IDEAS.md.

## Astra, round 1
Merged experts e2037d83 locally (55f415d4); file-layout Q1_0 GU safety fix 86a946bb is a separate cherry-pick after e2037d83. No change to planar defaults. Test: g++ -O1 -std=c++17 -I../src -I../src/include ../src/tests/test_iq_p2p_chain_m6.cpp -o row/check; row/check --planar-q1-guard; row/check.
Design: DESIGN.md. row/build.sh builds the one-row A/B standalone; row/addr.cpp tests its grid. Service clunlock-iq1-row1 submitted row1tiles once, do not duplicate. consume/build.sh is the second standalone for folding GU sum into Down (no engine dispatch). Do not use the latter object with the standard descriptor: part.slot is retagged, GU and Down scratch are disjoint. Both proposals are bounds only.
pl2 st16-on completed 00:04:23; result in fa90f79b (diagnostic, CPU load changed). Coordinator owns st1200; no resubmission. clmega already contains a35b2cc3. Sent 77f77261 to expose rank-0 FFN counts. Gate/CPU receipts e56bb9e3. UPDATE 97 now excludes new one-row and consume probes alone: history-adjusted impact below 200 us. Do not retry under a non-speed label. row1tiles submitted before that update; await its log.

## 00:17 handoff (supersedes waiting note)
row1tiles ended before grant: gpuq cancelled at 00:16:35, recorded via card.sh explain. No pending local jobs. Neither standalone is eligible for a new solo speed probe (both ~0.01 ms after history); do not label them trace or exact. CPU files row/{cpu.log,addr.cpp,row.hip,build.sh,eng.cpp,gate.py}, consume/{cpu.log,check.cpp,down.hip,build.sh,eng.cpp,gate.py}. These are isolated HIP probes, not installable overlays. Before any future bundle regenerate the gate object for each executable, recheck base-module requirements, reset every arm and rerun CPU checks/negative control. The original smoke model build pl2 predates the new strict tracing patch.
Next evidence required: coordinator st1200-* and clmega combined run at matched contexts with strict counts. No local st1200 files yet. Do not book a speedup. pl2 is already included via a35b2cc3 in iq1m/clmega. Use current commits 86a946bb (Q1 guard after e2037d83), 77f77261 (PATH), fa90f79b (st16), e56bb9e3 (proofs). Gate passed iq1m/main..HEAD. CPU test_iq_prefill{,_flow}_m6.cpp: g++ -std=c++17 -O1 -I../src -I../src/include TEST step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -o OUT. SKILLS 12/12 incl 00:15 irongate-loop. No separate audit yet.
Correction: clmega contains the code but mega4-p16 did NOT enable it. gu_row1_m6_f32_iq1s 81>0 is incompatible with planar and run4.sh omits the switch. Combined run failed scalar router. Wait for the corrected combined build, not a repeat of that run. st1200 still absent at 00:17.

## Round 2 handover 00:37 — UPDATE 100/101
Owner of experts too. Read experts/work/NOTES.md handover and INBOX. iq1m/experts 9e67a674 merged (e09c1b88). Shipped a35b2cc3 + e2037d83 are already with clmega. Local staging merge 266fd94d, offset fix b81cd2b7, strict FFN 67b6bace and slot guard ecc8ffeb. 83e63d11 receipts. All four CPU tests passed (joint/test.sh), gate iq1m/main..HEAD PASS. step/joint was stopped before the module pack finished because clmega owns the joint run; it is stale and NOT deployable. No local running jobs. Do not retry row1tiles or q1_sh_v1; the inherited job left the queue without a result in its log as of 00:37. Q1 shared proposal is disqualified by actual wrong FP32 tree irrespective of timing.
Run ../../loop.py clunlock first. Cycle 1 LEARN diagnostic st16-on 3130 us; cycle 2 JOIN 83e63d11 for BOTH flags, next LEARN requires clmega result (4589.3 us booked vs both off, 1986 history). No st1200 files. A joint run with both flags fixed on in every arm cannot isolate planar savings. No duplicate card submission. See TRIALS.md for width caveat: preserve evaluation order; no numerics changes authorized. Next structure must preserve sequential 8-sign table construction, half-block reductions and 5-part tree; not four-sign recombination. Independent audit pending.

## Round 3 — replay diagnostic
df67ce77 adds to test_iq_m6_step.cpp. Build: nice -n19 g++ -O1 -std=c++17 -I../src -I../src/include ../src/tests/test_iq_m6_step.cpp -o joint/replay; joint/replay. Existing cache test now compares actual planar Down lists before/after promotion and after a replay with promotion suppressed. No production switch or arithmetic change. CPU tests and merge gate PASS. clmega informed. Do not infer this caused any particular GPU failure.
mega5-both cancelled; replacement mega5-p16 uses both planar flags OFF per clmega/work/repeat.sh, NOT the cycle 2 JOIN. clmega plans separate planar validation and owns it. Do not substitute a zero or an unrelated delta for LEARN; coordinator asked how to defer pending JOIN. clmega working tree already includes explicit Q1 bit in shared holder key as well as sample bytes.

## Round 5 — 01:14, supersedes earlier pending notes
Merged clmega 556d2a1c incl clload a82dca78 and its Q1-aware holder key via 50134bc1. ccd7c192 coldsplit (bit 29) is a default-off diagnostic requested by clmega, not a speed change. It pins hits first, computes cached off-card experts in the same cold phase and first-encounter order as misses. Mixed 6/1/6 and planar traces PASS joint/split.log. clmega took the commit. mega5-p16 arm 0 at 11.071/30.269 ms is the current 16-token reference. Its first M6 had a cold hit and differed from warm replay; all 24 subsequent replay comparisons available were equal. Both planar switches OFF, so not the pending cycle 2 result.
Cycle 3 CARD fold1 log cards/fold1.log (card 0, real fixtures, local flags only) disproved iq1-stage-fold despite bit equality. Dropped gate entries in 811239db. fold/ files are archival only, not deployable. Cycle 4 dropped exact quarter sharing (198 us) and single-launch IQ1 tiles (197 us) under the 200 us history minimum. Three priced misses incl fold; no claim increases or mixed-width bundles. No local card jobs outstanding. Gate iq1m/main..HEAD PASS; SKILLS current.
Next: ../../loop.py clunlock (cycle 4 RANK). Need a distinct structure or fresh exact planar critical path from clmega, not more raw launch savings. JOIN closes the cycle now. Use RESULT for iq1-sum-tables,q1-gu-lut only after an attributable both-on vs both-off comparison; do not use mega5-p16. No standalone repeats of folded sums or q1sh. No independent audit yet.

## Round 6 — 01:23
Both existing planar switches HOLD, not merely pending. clmega informed. No credit or cycle 2 RESULT: unit-weight CPU comparison proves evaluation changes on real IQ1_S Down and Q1_0 Gate/Up (both m6z and M1 dedicated baseline). Reproduce with commands in proofs/{iq1-sum-tables,q1-gu-lut}/PROOF.md. joint/down_order and joint/q1_full return 1 for observed arithmetic mismatch, 2 on invalid input. 9efc06a8 changes only host simulation of the nibble reduction; GPU code unchanged.
Cycle 4 RANK next. No eligible arm or local card jobs. mega5-p1200 rc75 no EXACT (UPDATE 108 heat stop); use exact first, <=20 pairs and ~180 s load, clmega owns it. New proof f0f7d2a6 is a rejected estimate ONLY, not a deployable arm. Do not retry compact m6z, signed-dot L2 gather or token-lane DPP without new evidence.
Need updated combined exclusive MRI on the bit-stable file-layout build. Next structural target: avoid shared IQ1_S weight decode per token group while keeping file v11 lane, block, token order and exact scaled FMAs. No user approval for a different tree. No audit yet.

## Round 7 — 01:32
HEAD e4f725a3, clean, merge gate PASS joint/round7.gate. Cycle 4 RANK; six rejected screens. No local card jobs. Need new exclusive file-layout MRI or independently calibrated S memory model, not repeated v11/tables. No change to device arithmetic. No audit yet.
Reproduce: Q=../../iq1s/work; python3 ../src/tools/iq1_route_reuse.py $Q/qual/{all.trace,segments} joint/formats --place $Q/place/S302.place (joint/phase.log). Window order classification compares empty vs fully primed caches, not observed misses. joint/boundary.log from test_iq_m6_step.cpp shows separate FP32 partial required even without reordering. clmega informed.
python3 ../src/tools/iq1_replay_sizes.py ../../gate/math_engine/specs/ram/ds41_iq1m_tp3.json ../../iq1s/work/place/S302.place returns 1 for mismatch, joint/sizes.log. Never credit joint/{code,prose}.{16,1200}.log rejected ram-replay copy times. No model edits. UPDATE 109: no fan/guard changes.

## Round 8 — 01:39 CARD GUARD global hang, save for restart
Cycle 4 CARD iq1-down-offsets. 1aaefd7c proof, 198741b6 gate registration. 209 us left after history, no gain measured. offsets1 rc=queue (cards/offsets1.log), CARD GUARD before grant, no local device access. main/work/INBOX.md notified; only coordinator restarts. No waiting job, no CARD or LEARN until actual result.
Resume after coordinator restart: check updates, loop, gpuq status descriptions, run bash offsets/build.sh then bash offsets/prepare.sh (preflight and both gates, CPU), then VJ_LANE=clunlock ../../card.sh -p iq1-down-offsets -d "Checks whether compact signed weight tables speed up six-row expert output with bit-identical results on real weights." -t 45 offsets2 -- "$PWD/offsets/probe" --run "$PWD/offsets/mod" "$PWD/lut/experts_l7.bin". If slower remove temporary gate entry. Exact M6 v11 baseline unchanged in f174b892; merge at next convenient point. Latest mega6 @1200 12.350/33.849 ms EXACT.
Probe 22x36 counts 6,3,3, five pairs, fourteen singles. Found legacy tools/iq_m6_probe.cpp arrays labeled 22x36 actually total 38 (6,4,3,3, four pairs, fourteen singles). Fix all three copies and document old v9/v11 times as 22x38, not 22x36. No device claim. No audit yet.
01:41 3dec8832 fixed legacy 38-slot labeling issue above in all three probe paths; syntax and both six-by-six histograms PASS. Does not affect standalone offsets/ probe. joint/round8.gate PASS. faultguard.py status still STOPPED even though gpuq status managed empty. No retry until cleared by coordinator.
Round 9 UPDATE 112: no jobs until clearance. Cycle 4 CARD remains pending (offsets1 rc=queue). Refresh CPU controls and merge f174b892 before retry.

## Round 9 — 01:49 UPDATE 112
HEAD 7f33d022 clean, gate PASS joint/round9.gate. No card submission. Cycle 4 CARD offsets2 still the only ready test. Coordinator prohibits submissions until clearance. Requested a deferral mechanism: rc=queue cannot count as CARD, and no engine switch exists for JOIN. Keep CONTINUE. Do not clear any guard.
Rebuild command in Round 8 still applies after clearance. offsets/prepare.sh now uses m6 and tests/iq1_down_probe.hpp on both host and actual launch descriptors. offsets/down.hip reproducible via proofs/iq1-down-offsets/down.patch. Extra replay.cpp there passed ASan/UBSan. Preflight, strict and compiler gates passed on refreshed binaries. f174b892 merged. No whole-step gain or audit.
Q1 gu1q hold: see proofs/q1-gu-row1-m6/PROOF.md. joint/shallow9 and joint/q1_full9 built as documented; loader objects step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o. Check for new coordinator replies before more work. Next CPU candidate if RANK available: preserve the 32-lane Q1 file tree when batching flat gate/up; never substitute NPL8 row1 for it.

## 2026-12-25 Opus, cycle 6: one launch for all tokens
Flat layers (0-3, 9, 16) ran six dependent launches per kernel. Q1_0 Down: 80 groups on 60 CUs, about one wave per SIMD. The flat kernels put the token (or the row) on grid y. Switch: six-row sweep arm `<mask>+livegrid+flat` after the same `<mask>`; prints FLAT_ROUTED.
Rebuild and check: work/opus/{hc,prepare,cpu,even}.sh; shim/ runs kernel sources unchanged on the CPU (coroutines per lane, all buffer addresses checked); fix/ holds 22 real experts each of layers 0, 4, 7, 9. Dry run: opus/flat-run.sh --cpu 16|1200, kernels modflat, engine b/flat.
Handed to clmega (INBOX 03:20). Open: whole-step run. Next: why down_m6 IQ1_S takes 134 us when its instructions explain about 65; test sharing the activations per group.

## 12-25 Down IQ1_S (134 us), corrected 09:50
Cause, explained by `rows` (card 135.1 -> 87.6 us): the split over columns loads all three units at once. Every four rows read the activations again (address unit), copy them through local memory, and add up 32 lanes (arithmetic). The note of 04:44 "repeated activation reads are not the cause" was wrong as written: removing only them gave 2 %, because the other two units stayed full; removing all three costs together gave 35 %. Proof iq1-down-shared-x stays refuted for its own change (sharing the reads inside the old layout).

## Six-row IQ1_S Down, one output row per lane (25 December)
Source ops/kernels/vj_ds41_iq1m_down_rows.hip, three kernels vj_ds41_iq1m_down_rows_f32_{iq1s,iq1m,iq2xs}. Switch `downrows` (bit 30), off by default; which phases take it: down_rows_fits() in core/ds41_iq1m_m6_step.hpp (six tokens, 18 to 36 rows, at most six experts per token), otherwise the old kernel. Proofs iq1-down-rows and iq1-down-rows-typed. Whole step with IQ1_S only: -1,103 us (clmega, mega13-p1200).
Do not combine with `taskdirect` before the card run typed1 is read: 843 us slower with the first version of the kernel.
Working files in work/opus: rows_new.hip (same source), full.sh (all bit checks, one process each, with a wrong kernel as counter test), same.py (same.log from it), card_build.sh + card_probe.cpp + arms.txt (one-card run, all candidates in one load), units.py (time per unit).
Simulator copy: opus/simnew, 8a40d2d72d96 (current). Older copies opus/simtool (81b9c7ea7d1414cb) and simtool_e33d (times only). Simulations stop while a job holds two or more cards; that is not a hang.
Card: 87.4 to 87.9 us against 135.1 (cards/rows1.log).
Checks of the three-format version: opus/fin.sh -> fin.log, same2.log. Card probe for all formats with the task table in card and host memory: opus/card2.cpp, card2_build.sh, card2mod, arms2.txt. Engine build b/downrows3 with mod/dr3; opus/downrows3.sh 16|1200 is the dry run.

## Six-row IQ1_S gate/up, one output row per lane (prototype, 25 December)
ops/kernels/vj_ds41_iq1m_gu_rows.hip, not registered. One launch (120 groups of 768, flags -DVJ_WAVES=12 -DVJ_GROUPS=120 -DVJ_VGPR=40) for shared and single experts, after a small launch that splits the activations into FP16 halves (vj_ds41_iq1m_gu_split, 2.6 us; x is known before the router). Shared experts keep the sum order of gu_m6_v5, single ones that of gu_row1, so the bits stay.
Check and forecast: opus/gufin.sh -> gufin.log. Build and one layer: opus/gur.sh LAYER flags.
Open: other widths and expert mixes (up to 86 part rows and 40 pieces per group: a phase with more needs the old kernels), wiring, card.
Trap: __builtin_bit_cast of a vector element reads element 0; copy it to a scalar first.

## Next step (25 December, 09:56, before the restart of the PC)
1. Branch iq1m/clunlock is clean at 2051aecc: staging c0eaeaf9 merged, downrows for three formats, gate/up prototype. CPU checks are complete, nothing to repeat.
2. When the cards are open and mega14 and the prompt run (clprefill last30) are finished: work/opus/typed1.sh in the background (one card, name typed1; not submitted so far). Read it for: IQ1_M and IQ2_XS saved against 83.2 and 64.3 us, and `table=host` of the new IQ1_S kernel against `serial19` (is the taskdirect loss gone?).
3. Write the numbers into proofs/iq1-down-rows-typed (PROOF.md, "probe" per part in proof.json), then hand the commit to clmega: mask 0x5f5b5ffe as before, modules work/mod/dr3, build work/b/downrows3 (built from e72eeb54, code unchanged since then).
4. Gate/up IQ1_S rows (proof iq1-gu-rows, forecast 206.6 -> 171.4 us x 13 layers = 0.46 ms, history 0.29): the coordinator decides on a card probe. Missing: switch, lower limit of about 24 rows, capacity rule, split launch before the router.

## Gate/up rows in the engine (25 December, 10:20-11:30)
- Commit cfd4af73: switch `gurows` (bit 32, off): vj_ds41_iq1m_gu_split + vj_ds41_iq1m_gu_rows_f32_iq1s, used where gu_rows_fits() (24 rows or more, at most 32 experts, room 86 part rows / 40 pieces per group, counted with the kernel's own deal). Needs hybrid. Mask is 64 bits now (flowsw::Mask).
- Switch `gurowsq1` (bit 33, off): vj_ds41_iq1m_gu_rows_f32_q1_0, 16 waves of 16 rows on ONE table of 1,024 columns; a group = 256 outputs of one expert and one token (gu_m6z and gu_flat: 32 outputs per table). Replaces gu_m6z and gu_flat_q1_0.
- Simulator b7528db12e72, layer 4: gu_m6z 78.0, gu_flat (live today with switch flat) 64.2, new 53.3 us, equal bits.
- Compiler trap, second time: __builtin_bit_cast(unsigned, v.w) of a vector element reads element 0. Copy to a float first.
- Simulator gap (sent to clrule): neg modifier of v_cndmask_b32_e64 is ignored.
- Bank conflicts: writing the table with lane = quad*4 + sum hits two banks only (local memory 46 us per unit instead of 25). Write with lane = column index mod 32.

## 11:55 merge of staging 2a9bacc8
Committed, all CPU tests pass (m6_step, prefill_flow_m6, flow_m6, p2p_chain_m6, prefill_m6, dense_m6, state). Fixed: sweep arms were cut to 32 bits, bits 32/33 would never have switched. Running: opus/final.sh (final.log), opus/after.sh (after.log). Next: point the three proofs to sim/v_*.json, loop steps of cycle 8, typed1.sh with card4.

## 2026-12-25 14:03 state at the reset of the user (one track at a time, TRACK.md)
Handed over and merged by clmega: gurows (bit 32), gurowsq1 (33), typed Down (its bit 43, downtyped), my commit d712a2ae. EXACT on the cards in mega16 at six rows, 1,200 tokens (coordinator's message); no speed measured yet, that comes in track 3. Note: gurows makes about 553,000 scalar loads of 32 bytes per launch (count), the card may be slower than the forecast of 173 us.
Refuted in the simulator, see TRIALS.md: gu2 (238 us), tables of 2,048 sums (171 us at best, against 173 gurows).
Open, never on a card: opus/gu3b.hip = gurows with one local read per 8 weights, pairs by shift, mask and packed add. Strict gate PASS, 40 registers, no spills. Simulator result: none, run ended before a result. To repeat: card4 with opus/mod3, fixture L7, NODOWN=1 NOHOST=1.
Loop: cycle 9, LOOKUP done, PROVE open. Later ideas: IQ2_XS gate/up in rows (2 layers, about 245 us each in the trace).
