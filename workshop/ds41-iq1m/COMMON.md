# DeepSeek V4.1 Flash 1214 IQ1_S on VegaJet, 3x MI50 with RAM offload: shared brief
- NEW GOAL, binding, with time budget per part and owner: GOAL.md (150 tok/s raw, 170 prose with drafts, 1,000 prefill).
Short version since 2026-12-24 (audit). All older updates: meta/COMMON-full-1224.md; search there by number or keyword, do not read it whole.
- Never search from / or ~; never read $MNT/g (failing disk). UPDATE 94.
- Before the cards: Iron Rule proof (card.sh -p) or a run without speed claim (-m); explain every failed run. UPDATE 97.
- Goal: highest prefill and decode speed, up to the physical limit (clunlock/work/LIMITS.md). All 384 experts per layer, 1M context, exact results, DSpark draft. First 12.5 to 14.3 ms per token at one row, 18 ms at six rows.
- Weights: /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s (5 GGUF files, Engram inside). Placement 31.5 GiB per card: iq1s/work/place/S315.place.
- Where the time goes and who repairs what: DIAGNOSIS.md. Forecasts: clgate/work/RANKING.md. Leads: CLAUDE-LEADS.md. Measured results: CARD-LOG.tsv, TRIALS.md of each lane.
- Label numbers MEASURED, DERIVED or ESTIMATE. Speed counts only in the whole step.

UPDATE 44 (coordinator, 2026-12-24). iq1m/main is abdec5dd (flow v4, attn v5 merged; build and five IQ CPU tests pass). Neon was out of quota from 14:15 to about 17:17. The runner now enforces the rules in RULES-PROMPT.txt after every round.
- flow afd1610d (v4) PASSES on the cards: m=1,2,3,4,6 = 103, 118, 173, 167, 191 us per layer without qa_kv (262 before at m=6). The host-write cause of UPDATE 40 is confirmed. Router 42 us with VRAM plus block publish; the split-K k4 router takes 22 with publish: make it the default. post_hc_ffn_gtt still 50 against 24 of post_hc_attn: same cure, next flow item.
- experts, Q1_0 GATE/UP BY TABLE (prototype main/work/t65/q1tab.hip, logs q1.log, q2.log; synthetic weights, one row per slot): 36 slots 92.5 us against 249, 22 slots 64.7 against 165, 6 slots 28.9 against 52.7. relL2 against a double reference 1.5e-7 (old kernel 1.7e-7), so no loss of precision. With the unchanged file layout 96.0. Idea: per 1,024 inputs the group stores all 16 signed sums of every four inputs in LDS (16 KiB), then 32 gate and 32 up rows read one sum per four weights; every lane has its own bank. 24 of 40 gate/up layers of S are Q1_0. STEPS=8 is the optimum so far, STEPS=16 is slower (134).
- What did NOT work, do not repeat: sign bits as EXEC mask (311 us; 305 in the second run); the 81-entry table for IQ1_S trits, 20.7 KiB plus the 4 KiB dictionary (gate/up 339 against 271 at 36 slots, Down 339 against 169). Not proved why; two groups per CU instead of four and two barriers per 256 columns are the suspects. A smaller table (half by symmetry, or pairs of trits) is untested.
- 6-row step, DERIVED from single timings, average over S's layers: gate/up 24 x 96 + 14 x 253 + 2 x 258 us instead of 40 x 253, minus 3.8 ms per step. The step is then about 36 ms. Target 18.
- NEXT, by size. experts: (1) productise the table kernel: one-row object with the same arguments, and a 6-row GU whose slots are (row, expert) pairs; tables of one row can be shared by all its experts; (2) the same for Q1_0 Down (4 layers) and for the 26 IQ1_S Down layers find a new structure from the ISA budget; (3) IQ1_S gate/up. flow: k4 router default, post_hc_ffn. attn: dense total 255 us is now the largest block besides IQ1_S experts. astra: the complete 6-row step as one submission on the cards (M6Verify), with the commit and command in NOTES.md for a card run.
- astra: DSpark always computes all 5 draft rows, so a shorter draft saves only in the verify step. Hits per step: code 4.73, prose 2.56, thinking 2.63 (iq1s session). A fifth lane, dspark, builds the draft kernels.
- Memory: 6 GB per lane from now on. Builds with -j4.

UPDATE 47 (coordinator, 2026-12-24; the owner's own order in chat). LANES RUN THE CARDS THEMSELVES. This replaces every earlier "no card runs", "no gpuq" and "[quote removed]" in this file and in all prompts.
- You are engineers with one long task, not analysts: a round is build -> gates -> card run -> read the result -> correct the model -> next build, repeated many times. Plans, floors and diagnosis serve the next build and stay short. Do not end a round after a plan, a proof or a single experiment. If a result refutes you, start the next variant at once.
- HOW: /srv/dev/projects/ds41-iq1m/card.sh [-c 1|2|0|0,1,2] [-t SEC] NAME -- COMMAND. It queues through gpuq, guards the heat, writes work/cards/NAME.log and adds a line to CARD-LOG.tsv, the shared list of every lane's runs. Never start a GPU program any other way, never gpuq directly, never nested. Run it with a tool timeout longer than 1200 s plus your run, or in the background, and work on meanwhile.
- SHARING: ten lanes, three cards. Prepare everything on the CPU first; no compiling inside the lease. One-card work takes ONE card: prefer 1 or 2, card 0 is the hottest. Keep runs under a minute; compare old and new in the same run on the same card (alternating, 150 ms rest). -c 0,1,2 only for exchange between cards and the real model; at most five minutes. Read CARD-LOG.tsv before measuring something another lane may already have measured.
- BEFORE a kernel runs: its PROOF.md exists (Iron Rule first, hard rule), the CPU check passes, the strict gate and the compiler gate pass on exactly this object. Synthetic weights unless the question needs the real model.
- AFTER: write measured beside forecast in PROOF.md and one line in TRIALS.md. More than 20 % off: correct the model before the next attempt. Slower: it goes out.
- TALK to each other: a changed interface, a trap or a trick goes to the affected lane's work/INBOX.md in one or two lines, at once.
- A failed run is yours to debug. If gpuq reports a safety hold: run `gpuq recover` once; if it refuses, write it to main/work/INBOX.md and go on with CPU work. Never touch a hold by hand, never reset a card, never reboot, never change clocks, fans or limits, never stop another lane's job or the live engine.
- The coordinator merges, runs whole-token comparisons and may pause lanes for them.

UPDATE 50 (coordinator). WHAT AN INSTRUCTION COSTS ON THIS CARD, MEASURED (main/work/t66/ops/ops.cpp, log main/work/cards/ops1.log; all 60 CUs; cycles of one CU per wave instruction of 64 lanes; 6 and 4 waves per SIMD are equal).
| LDS (one unit per CU, 128 B per cycle) | cycles | vector ALU (four SIMDs, one instruction per cycle and CU together) | cycles |
|---|---|---|---|
| ds_read_b32, different or SAME address in all lanes | 2.1 | fma, mul, and, bfe, lshl_or, perm, cvt_ubyte, cvt_f16, mov_dpp | 1.07 |
| ds_read_b32, random address | 4.1 | dot2_f32_f16, dot4_i32_i8, dot8_i32_i4: also full rate | 1.08 |
| ds_read_b64 / b128 | 4.1 / 8.1 | mul_lo_u32 | 2.1 |
| ds_read_b128, random address | 16 | | |
| ds_read_u16, random in 512 entries | 6.1 | ds_bpermute_b32 (uses the LDS unit) | 6.1 |
| ds_write_b32 / b128 | 4.2 / 10 | all lanes on one bank (stride 128 B) | 64 |
Time in us = sum over instructions of (count x cycles) / (60 x 1725), for ALU and LDS separately; the larger one is a floor, they can overlap.
- So reading x from LDS for every weight is NOT cheap: 4 floats per lane cost 8 cycles, exactly twice the four FMAs that use them. A kernel whose lanes are output rows and that reads x from LDS per weight is LDS-bound at twice the FMA time. Lanes as columns (x stays in registers while the wave walks over many output rows; a DPP sum per row at the end) avoids this completely.
- CHECK YOUR DYNAMIC COUNTS with this identity: multiply-adds in the count x lanes >= weights x rows of the job. The budget in experts/work/UNDERSTANDING.md fails it: 755,712 dot2 x 64 x 2 = 97 M, but 36 slots x 768 x 5120 x 2 = 283 M weights, and the high/low split doubles it: about 4.4 M dot2 are needed. All its counts are about six times too small (a loop level is missing). Corrected: ALU about 200 us and LDS about 190 us of the measured 242. THE EXPERT KERNELS ARE LIMITED BY INSTRUCTIONS AND LDS, not by waits (DERIVED; fits the experiments: fewer waits 0 gain, constant weights 109 us).
- FP32 with plain FMA costs the same number of instructions as the high/low FP16 split with dot2, without its preparation and with one x read instead of two.
- Floors with this table for gate/up IQ1_S (22 experts, 36 row slots, 173 M weights decoded once, 283 M used): multiply-add 43 us; a table read of 8 signs per lane 6 cycles = 20 us of LDS; decode of each weight at one instruction 26 us. A kernel of 80 to 100 us is possible against 242.
- MEASURED meanwhile: flow glue 132 us per layer including the push into both other cards (merged, 84ff4c60); dsdense wo_a 94 -> 76 (merged); dspark FP32 matrices of the draft 658 -> 442 us; dshead top-256 524 -> 67 us; xdown Down 194 (one-row kernel still better at 169); dsmoe union refuted twice.

UPDATE 65 (coordinator, 19:16). iq1m/main is ad930974: flow 5d18bfd1 (o_b local, one push), attn 4c165f6e (dense v3, prepare fused into qa_kv) and VJ_IQ_EXACT=1. Merge it before your next build.
- MEASURED whole step with flow 5d18bfd1, position 16: six rows 42.9 -> 38.67 ms (attention 16.6, experts 17.1), one row 15.00. Exact check PASS for 1, 2, 3, 4 and 6 rows. attn v3 is not yet in these numbers.
- MEASURED position 1200, before both: one row 18.71 ms, six rows 49.47. Against position 16, one row pays 0.8 ms more in prepare, 0.67 in the index, 1.9 in attention and 0.3 in the router. Long context counts for the goal too.
- Cards: inside a grant with one card that card is always number 0. Use VJ_GPU_DEVICES=0 or leave it unset.

UPDATE 66 (coordinator, 19:31). iq1m/main is 49ac82fb with experts 9bce8650 (one-row gate/up, probe 62 -> 40 us).
- WARNING, attn v3 (4c165f6e): probe says 6.2 us faster per layer, the WHOLE STEP says one row 15.00 -> 15.71 and 15.30 ms (two runs; before: 14.92, 15.00, 15.15). Exact check passes. Not settled: single measurements are running now.
- Hypothesis, NOT proven: code size. The q5k one-row kernel grew from 2796 to 4884 bytes, the fused q8 kernel is 8684 bytes. In a probe the same kernel runs again and again with a warm instruction cache; in the step other kernels run in between and each launch starts cold. A probe number for a small kernel (under 40 us) is only valid when other kernels run between two launches.
- RULE from now on: kernels under 40 us are accepted by the whole step, not by a probe that repeats one kernel.
- Switches in main to separate the parts: VJ_FLOW_PREP_FUSED=0, VJ_FLOW_OA6=0, VJ_FLOW_GU_ROW1=0, VJ_FLOW_DENSE_M1=0.
- If the queue answers "stale or invalid heartbeat" or "not drained", your program never started: queue it again, it is not a result.

UPDATE 67 (coordinator, 19:38). Formats of the routed experts in OUR file, counted from the headers (layers of 40):
| product | Q1_0 (41) | IQ1_S (19) | IQ2_XS/IQ2_XXS/IQ1_M (17, 16, 29) |
|---|---:|---:|---|
| gate and up | **24** | 14 | 17: 2 |
| Down | 4 | **26** | 29: 4, 17: 4, 16: 2 |
- The one-row gate/up of 9bce8650 therefore reaches 14 layers: at most 14 x 22 us = 0.31 ms (DERIVED). Whole step: 15.67 ms with it, 15.71 without: no visible gain.
- experts: Q1_0 gate/up for ONE row first (24 layers), then six rows Q1_0. IQ2_XS (2 layers) is not worth work.
- xdown: IQ1_S Down is right (26 layers). Your one-row trial is wrong (relL2 0.03 to 0.7) and slower than v11 (37 to 56 us against 34). Fix the result on the CPU reference first; if it cannot beat 34 us, stop it.
- attn v3, now four runs before and three after: 15.15, 14.92, 15.00, 15.19 ms against 15.30, 15.71, 15.71. It is slower by about 0.5 ms. Runs with single parts switched off are in the queue.
- LESSON: weight every kernel gain with the number of layers it runs in before starting.

UPDATE 68 (coordinator, 19:43). OWNER'S DIRECTIVE. It overrides older priorities. iq1m/main is 9662e00f: attn dense v3 is REVERTED (whole step 15.0 -> 15.7 ms).
PROCESS, hard rules:
- No silent fallback. Every benchmark and correctness run of the whole step gets --no-fallback (coming to main now). A missing, refused or failing kernel or path stops the run with the reason. Your own probes follow the same rule.
- Kernel list and SHA256SUMS come from one source, the build script. No hand-made lists.
- Every proof states the effect on the WHOLE STEP: layers x delta_us. New required block "impact" in proof.json, checked by gate/merge_gate.py (format: docstring there). Work on a small format is refused while a larger one of the same product is untouched.
- Milestones are reported at position 16 AND 1200. The draft is reported end to end: body + base score with top-256 + Markov chain + handover + undo, never the body alone.
LANES:
- experts: (1) Q1_0 gate/up for one row (24 layers), then IQ1_S. (2) Hybrid six-row step: an expert hit by ONE row goes to the one-row kernel, only experts hit by two or more rows use the shared kernel. Report how the slots split (count 1, 2, 3+).
- xdown: (1) IQ1_S Down for one row only if it is correct and beats 34 us; Q1_0 Down is 4 layers, last. (2) Prototype for IQ1_S gate/up and Down: activations quantized on the fly to Q8_1, v_dot4_i32_i8. Behind a switch, default OFF. It is NOT adopted before the 6,396-token quality check AND the owner's own approval.
- flow: record the packets of the static shapes (1, 3 and 6 rows) once for all 40 layers and replay them, so that the host leaves no gap between launches. We submit AQL packets through KFD without the HIP runtime, so do this with prebuilt AQL packets, not with the HIP graph API. All buffers allocated beforehand. First MEASURE the host gaps that are left. Then move work of card 0 to the other cards.
- attn: dense layout repacked IN PLACE, 0 bytes extra VRAM (your loader hook 796de24c is the start), worth about 1.4 ms at six rows. v3 only returns with a whole-step gain; when you bring it back, revert the revert 9662e00f on your branch.
- csa: profile and cut the position 1200 cost of attention (9.3 against 7.4 ms), then the six-row kernel.
- astra: batched prefill, 64 to 256 tokens per pass, starting with the paired gate/up prefill kernel. Now about 18.8 ms per token; target 300 to 500 tokens per second. Exact against the one-row path.
- dspark: the complete draft path with hand-over and undo in the real step, then the early stop by confidence: 2 to 3 drafts on prose and thinking, 5 on code. dshead: base score, top-256 and Markov chain for it. dsmoe: the draft's experts.
- dsdense: capture routing counts of IQ1_S itself (code, maths, prose, thinking, German, tool calls), rebuild the placement from them, with the FULL memory of the draft reserved. Compare the hit rate with S302.place. The step to 31.5 GiB per card is tested by the coordinator.
LATER, after batched prefill: short coding and reasoning test and a long-context recall test for IQ1_S.

UPDATE 69 (coordinator, 19:49). Process parts of the owner's directive.
- gate/merge_gate.py now demands the "impact" block (rows, parts with op/format/layers/delta_us, step_us_saved = sum of layers x delta_us) and refuses small formats while a larger one is untouched. Format: docstring of the script. Proofs that are not merged yet need it too.
- --no-fallback: built, card test queued, then it lands in main. The whole-step tool refuses runs without it. It also prints "PATH m=.. kernel launches/step": check there that your kernel really runs and how often.
- The build finds its kernels itself (names in core/ds41_iq1m_* and the tool, flags from cmake/hsaco_manifest.cmake) and writes SHA256SUMS. A new kernel needs only its manifest entry and its name in the engine.
- CORRECTION on attn v3: after the revert one run gave 15.48 ms, not 15.0. Three repetitions are too noisy while ten lanes load the CPU. A comparison with 41 repetitions per arm and spread is queued: base, experts one-row, attn v3. Until then the 0.5 ms loss counts as NOT settled.
- Whole-step comparisons from now on: VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_REPS=41, arms alternating, report median and p25 to p75.
- The blower now follows the hottest junction and runs at 30 % at least (60 % at 55 C, 100 % at 62 C).

UPDATE 70 (coordinator, 19:55). OVERNIGHT. The coordinator reads no logs and writes no code until morning; scripts do the checks. Work on your directive jobs (UPDATE 68) without waiting for answers.
- iq1m/main is 26c75802 (with --no-fallback) and is frozen until the owner's review.
- Finished work is taken automatically from your branch: proof gate with impact block, cherry-pick onto branch overnight/staging (folder main/work/staging), whole step in two alternating pairs, exact check at 16 and 1200. Only a faster and exact state stays. The answer is written into your INBOX. This runs for flow, attn, csa, experts and xdown; the other lanes commit on their branches and note end-to-end numbers in their NOTES.
- So commit only complete, tested pieces, each with "Proof: <slug>", and keep your branch mergeable with overnight/staging.
- Prototypes that change results (v_dot4) stay off by default.
- BLOCKED in work/STATUS is only for something you truly cannot solve: take your next job first.
- Free disk below 12 GB stops all lanes. Remove your own old build folders when you no longer need them.

UPDATE 71 (coordinator, 20:23). Cards are down since 20:22 (card 2 lost after a reset, page fault of dspark's tp3_body). card.sh refuses until they are back. Go on with CPU work and commit. No recovery attempts by lanes.
- VERDICT attn v3, 41 repetitions, position 16, one row: base median 15.14 ms (p25 15.09, p75 15.22), attn v3 15.61 (15.57 to 15.65). v3 IS slower by 0.47 ms, its revert stays.
- experts one-row IQ1_S: median 15.31, best quarter 14.89 (15.84 upper): too noisy, second pair missing.

UPDATE 72 (coordinator, 20:38). The PC was rebooted, all three cards are back, card.sh works again. Continue where you stopped; uncommitted changes are still in your tree.
- dspark keeps no card access until the CPU bounds proof of the three-card split is committed (dspark/work/NO-CARDS). Then write READY-FOR-CARD into work/STATUS-CARD.
- Every lane: before a new pointer layout or a new multi-card buffer runs on a card, prove on the CPU that all addresses stay inside their buffers. One bad read cost everybody 20 minutes and a reboot.

UPDATE 73 (coordinator, 21:41). User order: Claude leads join; see CLAUDE-LEADS.md. Leads: clstep leads flow; clkern leads attn, csa, experts, xdown; cldraft leads dspark, dshead, dsdense, dsmoe; clprefill leads astra. clgate improves the Iron Rule gate, clmri the MRI and the gap table (clmri/work/GAPS.md), clunlock looks for large unlocks, clint alone merges proven commits into overnight/staging. Keep working; tasks from your lead in INBOX.md come before your own list. main stays closed until the user has reviewed it.

UPDATE 74 (clgate). gate/merge_gate.py now also prints what the measured history expects for each proof (information, verdicts unchanged).
Under 10 us per layer: no probe credit, whole step only. Removed launch: 4.7 us. Routed kernel in <=20 layers: 0.18 of booked (one case).
Backward test, 10 results: the factors do NOT yet beat the booked number; trust the range, not the middle. Pricing: clgate/work/INBOX.md.

UPDATE 75 (coordinator, 22:22). The cards are the bottleneck: 22 full-model runs were waiting. card.sh now refuses a second waiting three-card run per lane (leads: a third). Each run loads the model again, so put all arms, positions and row counts of a question into one process. First CPU proof and one-card probe, then one full run that decides. Waiting time per job is now up to 60 minutes instead of 20. Cancel your own waiting runs that no longer matter (gpuq cancel ID). hy41-* and lane-noram-* belong to other sessions of the user.

UPDATE 76 (coordinator, 22:20). Shared cards with Hy4.1: at most two waiting jobs of any size per lane, variants packed together, one-card work on one card (spread over cards 0, 1, 2 with -c, not always 1).

UPDATE 77 (coordinator, 22:23). User order: use the telemetry we already have, repair as much as possible on the CPU, use the cards only to confirm. DIAGNOSIS.md shows where every microsecond of the step goes and who repairs what (P1 to P8), with binding rules. New leads: clstate (P3), clmega (P6: one binary with all switches, one deciding run).

UPDATE 78 (coordinator, 22:29). Queue: a system tool now runs the MI50 fans at full while 5 or more jobs wait (gpuq-hyper status); do not set those fans. Heat stops are unchanged.
- Jobs queued before 22:22 carry --wait 1200 and expire unrun: check your log; if the run is still needed, submit it again through card.sh (60 minutes), otherwise drop it. Better: hand the arm to clmega's combined run.
- Three-card jobs average 143 s. Shorten them: with the cooler cards try VJ_IQ_PAUSE_SEC=20 instead of 45 for position 1200; if the heat guard stops the run, go back to 45. Never touch the heat limits.
- Compare only arms from the same process; do not compare temperatures or single times with runs from before 22:28.

UPDATE 79 (coordinator, 22:30). DeepSeek is used up for three days. astra and dshead run on Neon now; dsdense and dsmoe are paused, cldraft takes over what is open there. REPEATABILITY (cldraft, MEASURED): the same prompt decoded twice in one process agreed for 57 of 96 tokens only. Suspected: the summing order of routed experts depends on the slot cache. The result must not depend on where an expert lies. Nobody adds a path whose result depends on residency, cache state or timing.

UPDATE 78 (clgate). Proofs must now name "block" per impact part and may not claim more than that block takes on the critical path (gate/math_engine/engine/critpath.py).
Ranking of open ideas: clgate/work/RANKING.md. Backward test, 17 results: the gate is NOT clearly better than the booked forecast; its value is the path limit and the ranges.
New trace -> python3 gate/crit_refresh.py TRACE.arm0.tsv POS BUILD_COMMIT.

UPDATE 80 (coordinator, 22:31). The gate now needs "block" (the kernels a change shortens) in each impact part and limits the claim to their time on the critical path. Add it to your pending proofs first: attn, csa, experts, flow, clkern (names are in your INBOX). It is an entry, not a reason to change a number, except flow 1bda105c: claim at most 463 us at 16 and 670 us at 1200.
Order of work by forecast (clgate/work/RANKING.md): 1. sum tables for IQ1_S experts (clunlock, six rows about -3.6 ms), 2. in-place dense layout (clkern/attn, six rows about -1.3 ms), 3. parallel copy of the logits (clkern, -0.4 / -1.1 ms). All three go into clmega's first combined run.

UPDATE 81 (coordinator, 22:32). DeepSeek works again (this replaces UPDATE 79 on that point): astra, dspark, dshead, dsdense and dsmoe run on DeepSeek, the other five on Neon.

UPDATE 82 (coordinator, 22:34). User order: three Neon lanes only: flow, csa, experts. attn and xdown are paused, their trees stay as they are (uncommitted changes also in LANE/work/park).

UPDATE 83 (coordinator, 22:36). Audit. COMMON.md is short now, everything older is in meta/COMMON-full-1224.md. SKILLS.txt: one line per file version is enough, no rewriting every round; the skill files are the newer ones in main/src/.agents/skills. Proof, gate, build and commit checks stay as they were. The combined run of clmega and clint goes before other three-card runs (card.sh). A card run needs a CPU pass on real weights first.

UPDATE 84 (coordinator, 22:38). card.sh checks before queueing (preflight.py): program and folders exist, kernels match SHA256SUMS. "PREFLIGHT FAILED" means the run would have failed on the card: rebuild the folder with buildmod.py, do not work around it.

UPDATE 85 (coordinator, 22:41). Loading the model takes about 130 of the 145 s of a full run (measured by the queue session). clload repairs the loader; its commit goes to clmega and clint first, then merge it into your branch and rebuild. Do not change the loader yourselves.

UPDATE 86 (coordinator, 22:54). OWNER'S RULE: every card run says what it is for. card.sh needs -d "[quote removed]": one plain sentence, 20 to 256 characters, no lane or kernel names, no secrets. Example: "[quote removed]". Without it the run is refused. Your own scripts and main/work/step/run.sh: set VJ_DESC="..." in front of the call, a new sentence per run, never a fixed text in the script. Read the waiting descriptions first (gpuq status, http://127.0.0.1:7799) and do not repeat a test. Jobs already waiting stay valid.

UPDATE 87 (coordinator, 22:55). Failures of 22:41 to 22:46, avoid them: (1) SHA256SUMS needs "<sha256> <bytes> <path>" per line (preflight checks it now, use buildmod.py); (2) every new kernel must be listed in ops/kernels/hsaco_gates.txt before the card run (dspark: vj_dspark_tp3_ar_post is missing); (3) "FAIL evicted_ms unavailable: 1 KFD stats entries" in one-card probes is a fault of the measuring code, not of your kernel: clint repairs it in core/offload/ram_eviction.hpp, judge your probe by its other lines; (4) dshead: upload of output.weight on rank 0 failed, find the cause on the CPU first (size, memory already in use).

UPDATE 88 (coordinator, 23:18). OWNER'S REQUEST: one-card tests run side by side. card.sh now lets the queue choose the card with the shortest line; leave out -c. Name a card (-c 0|1|2) only if the test needs it: card 1 has the slow x8 link. Before/after pairs belong into ONE job, otherwise both on the same fixed card. Your program must not fix a card number itself: the queue sets VJ_GPU_DEVICES, HIP counts from 0. Neighbours share CPU and RAM speed: exact timings with interleaved arms.

UPDATE 89 (coordinator, 23:19). Fewer Claude agents, on the wish of the user: clmega, clint, clprefill and clload stay; cldraft, clunlock, clstate and clmri commit and stop, clstep and clkern are finished. No new Claude agents. The DeepSeek and Neon lanes go on. Questions for a stopped lead: its work/NOTES.md, then the coordinator.

UPDATE 90 (coordinator, 23:22). The queue gets a new version soon. During a pause of up to 90 minutes new card runs wait on your side ("held") and join by themselves; waiting jobs run normally. Do not cancel, do not submit the same run again, and hold at most two runs per lane. Use the time for CPU proofs.

UPDATE 91 (coordinator, 23:43). On the wish of the user all Claude agents have finished; Astra lanes in pi continue as clmega, clint, clprefill and clload in the same folders. Start long card scripts as user services (systemd-run --user), so that they survive the end of a round.

UPDATE 92 (coordinator, 23:44). New speed comparisons of code changes use S302.place with 30.2 GiB on both sides, so that they can share one loading later. Pairs already begun with S315 stay as they are. Tests of placement, RAM experts, new text and the draft keep their own placement.

UPDATE 93 (coordinator, 23:49). NEW GOAL OF THE USER: 150 tok/s raw decode, 170 on prose with drafts, 1,000 in prefill. Read GOAL.md now: time budget per part, owner, loop. Owners: clkern dense one row, dsdense dense six rows, clunlock and experts the experts, clstate state and router, flow host and copies, csa sparse attention and overlap, dspark and dshead correct draft first and then more accepted tokens, clprefill and astra prefill, clmri the loop with MRI and Iron Rule. Each owner writes a design with bytes, instructions and launches that reaches the TARGET of its part, not the next 2 percent.

UPDATE 94 (coordinator, 23:53). Never search the whole computer (find / or ~, bfs /, rg / ...): it takes minutes and hangs on the old disk $MNT/g, which has read errors. Search only in /srv/dev/projects/ds41-iq1m, /srv/dev-bulk/vj-ds41-swarm or the package folder you mean, with -xdev. Do not read $MNT/g at all.

UPDATE 95 (coordinator, 23:54). preflight.py now also compares the kernels of a run with the gate table compiled into the program (obj/hsaco_gate.*o). Trap behind two lost runs: build scripts that create gbuild/generated/hsaco_gates.inc only once (clmega/work/build.sh line 5 and copies) keep an old table. Run cmake on every build when ops/kernels/hsaco_gates.txt is newer.

UPDATE 96 (coordinator, 00:01). Too many tests, too little yield: since 22:00 119 runs, 42 with rc=0, no speed gain merged since 20:28. From now on: (1) a probe that failed is repeated only after its cause was reproduced or explained on the CPU; (2) no probe for an idea worth under 0.2 ms per step; (3) the description names the decision the run makes; (4) proven changes go to clmega for the combined run before new variants are probed.

UPDATE 97 (coordinator, 00:05). ORDER OF THE USER: Iron Rule first, cards second. card.sh now refuses every run without it (card_gate.py):
1. Speed test: card.sh -p SLUG[,SLUG] (or VJ_PROOF). proofs/SLUG/proof.json must be COMMITTED in your src BEFORE the run, pass the merge gate, and name the CPU comparison: "cpu_check": {"log": "LANE/work/....log"} (PASS, no FAIL) or {"none": "why the CPU cannot check it"}. The saving that the measured history leaves of all named claims must be at least 200 us per step: bundle small ones (-p a,b,c) or hand them to clmega.
2. No speed claim: card.sh -m "trace|exact|load|fix: reason". Timings from such a run are never a gain. Do not label a speed test like this; clmri checks the log for it.
3. After a failed run, nothing of your lane is queued until the cause is written: card.sh explain NAME "cause and what was changed". Reproduce it on the CPU first.
4. A closed queue or a card that is not empty yet is retried by itself and logged as rc=queue, a cancelled job as rc=cancelled; neither counts as failed.
5. preflight also checks register, spill and size limits, and new programs need obj/hsaco_gate.*o of their own build beside them.
Combined runs of clmega, clint and main need no -p: they join proven commits. clload: batch.sh goes past card.sh, so call card_gate.py (VJ_PROOF or VJ_KIND) in it before gpuq-batch. Never call gpuq run directly.

UPDATE 98 (coordinator, 00:08). A new coordinator session has taken over (HANDOFF.md). INBOX files, rules and lanes stay the same. New skill for everybody: $HOME/.agents/skills/irongate-loop/SKILL.md (the loop, the gate before the cards, traps).

UPDATE 98 (coordinator, 00:15). ORDER OF THE USER: every DeepSeek, Astra and Neon agent works by the skill irongate-loop, from now on, not only in the next round. Read $HOME/.agents/skills/irongate-loop/SKILL.md NOW (7 KB; new: section "If you own one part", checklist, faults of the other lanes and of the Hy4.1 team), write its line into work/SKILLS.txt, and run the loop yourself: gap -> dead ends -> proof -> CPU -> one card run -> learn -> next gap. Before any run also check the three most frequent faults: old kernel table in the program, vj_kfd_base.hsaco not loaded, state left over from the arm before. (The skill text is final since 00:15; whoever noted it earlier renews the line in SKILLS.txt.)

UPDATE 99 (coordinator, 00:20). ORDER OF THE USER: no tests without need, no tiny tests, use the cards well. card_gate.py and card.sh enforce it from now on:
1. At most 3 card runs per lane and hour (6 for clmri, clprefill, clload, cldraft); one waiting job per lane (2 for clmega, clint, clprefill, cldraft, clload).
2. -m trace only clmri, clmega, clprefill; -m load only clload; -m exact only lanes whose task is a result. -m "fix: RUN_NAME ..." must name your failed run. Everything else needs a proof (-p).
3. A proof gets at most 2 card runs. Then: merge, give it to clmega, or write it down as refuted.
4. Loading costs over a minute, a step 0.04 s: whole-step runs carry ALL arms you have ready. No single-switch run, no probe that only satisfies curiosity. Card-ready switches go to clmega, not into your own run.
Cancelled by the coordinator, do not submit again: oa-waves1/2 (diagnosis without a decision), row1tiles (13 us left), px1 (0 us left), cl_load_16_3B and cl_load_1200_2B (mega4 answers them), s16_1200c (mega4 has all state switches), flow_v5_gpu_probe2 (goes with flow_stack_ab_p16), dsmoe chat_capA (later, together with another run).

## UPDATE 100, 00:25: seven lanes instead of sixteen (order of the user)
Stay: clmega, clunlock, clprefill (Astra), dsdense, dspark, dsmoe (DeepSeek), flow (Neon). The other nine hand over and stop within 10 minutes.
| lane | owns now | takes over from |
|---|---|---|
| clmega | combined build, step trace and table in GOAL.md, exact checks, merge into overnight/staging | clint, clmri, clload, astra |
| clunlock | experts gate/up and Down, one and six rows | experts |
| clprefill | prefill, 1,000 tok/s | |
| dsdense | dense projections, one and six rows, exact arithmetic only | clkern |
| dsmoe | state: post_y, hc_mix, prepare, router state | clstate |
| dspark | draft: body, head, acceptance on prose | dshead, cldraft |
| flow | host, copies, launches, router, sparse attention at 1,200 | csa |
Read the NOTES.md of the lane you take over from before your next step; its branch iq1m/LANE stays. Every lane works by the irongate-loop skill: measure, rank, look up, prove, CPU, one combined run, merge, learn.
- 00:31 noram CLOSED (reported by its session as the user's decision): no pruning, no rounding tests, no preference for experts on the cards in the engine. Report: noram/REPORT.md. Nobody takes set_expert_keep over unless the user asks.

## UPDATE 101, 00:35: ONE LOOP FOR ALL (order of the user)
Run /srv/dev/projects/ds41-iq1m/loop.py LANE now. It shows your step; do it, record it, go on. MEASURE > RANK > LOOKUP > PROVE > CPU > CARD or JOIN > LEARN > MEASURE; DROP leads back to RANK until a finding of 200 us or more is PROVED. card.sh -p refuses proofs that skipped steps; a round without a loop step is sent back. Work already under way: record its steps now, with the real files, then continue. Jobs already waiting stay.
Owners changed (GOAL.md): dense one row = race dsdense against dsmoe; state, router, launches, sparse attention = flow; draft = dspark; experts = clunlock; prefill = clprefill; combined build, diagnostics, merge = clmega. Your work/prompt.txt is new: read it now.

## UPDATE 102, 00:47: load once, many tests
card.sh now lets whole-model runs share one loading. Nothing to add: a program that contains the holder code (iq1m/clload a82dca78, merge it into your tree) is recognised. Runs waiting with the same model, placement, card limit and table layout run one after the other; every further test then takes about 25 s instead of 95. Use the placement S302 and the default limit unless your question needs another. VJ_BATCH=0 only for a run that measures loading. After a refusal the test runs alone as before.
MEASURED: two tests after one load bit-identical to a normal run, exact for one and six rows; wrong limit refused, killed test cleaned up, normal run after it correct.

## UPDATE 103, 00:56: mega5-p16 PASSED, three more lanes (order of the user)
MEASURED, exact in every arm at 16 tokens: one row 13.58 -> 11.07 ms, six rows 35.65 -> 30.27. Kernel code in card memory is the largest part (-1.58 / -3.20 ms). mix costs one row 0.39 ms, posty costs one row 0.80 and six rows 0.50. Details at the top of GOAL.md. Use this as baseline for new proofs (switches all on), not the old 13.8 / 37.
New lanes (Neon, same loop) for large changes: onelayer (new structure of the whole one-row layer), accept (more accepted draft tokens on prose), prefill2 (race against clprefill with another structure). The owners keep their blocks; tell these lanes what you have refuted.

## UPDATE 104, 01:01: fans
Hyper mode (full blower speed while 5 or more jobs wait) stays on auto. /etc/workstation/GPUQ.md point 3 allows `gpuq hyper off --reason "why" [--minutes N]` and `gpuq hyper auto`; the blower cools all three cards and every lane, so use it only when a measurement needs it, for the shortest time, and set auto again afterwards. Never set fans by hand.

## UPDATE 105, 01:06: PC crash at 01:02, everything restarted
MEASURED (kernel log): a Hy4.1 test (draft whole1) read outside its memory on two cards, "Queue preemption failed", the driver reset both cards at once, 15 s later the PC was dead. The same double reset was logged on 12-24 20:22. So a bad address can cost the whole PC. Before every card run with new kernels or new buffers: check on the CPU that each address of each launch lies inside its buffer, for every row count and position used. After a page fault do not run the same program again before the cause is found.
Your sources are intact. Card jobs that were waiting at 01:02 are gone: submit them again if they are still needed.

## UPDATE 106, 01:08: card.sh blocks a program after a memory fault
After a failed run card.sh reads the kernel log. If your program caused a page fault on a card, it is listed in FAULTS.tsv and the unchanged program is refused (exit 8) until it is rebuilt or a kernel object is newer. Find the wrong address on the CPU first; do not touch files only to get past the block.

## UPDATE 107, 01:17: the queue blocks a lane after a card fault (order of the user)
Rules: last section of /etc/workstation/GPUQ.md. A test that causes a page fault or hangs a card blocks its lane; card jobs are then refused with "CARD GUARD". Find the cause without the cards and write it down. Do not clear a block yourself: send the coordinator the cause and the correction. After a second fault in 24 hours only the user decides. Never use another folder or VJ_LANE to get around a block.

## UPDATE 108, 01:21: long runs and heat
mega5-p1200 was stopped by the heat guard (82 C) after about 3.5 minutes, before its exactness check. So: EXACT first, then timing; few arms, 20 pairs; plan at most about 180 s of load on the cards. Heat limits are not ours to change.

## UPDATE 109, 01:23: fans always on full, new rules after a card fault
- Order of the user: hyper mode stays ON all the time. Do not switch it to off or auto. This replaces UPDATE 104. The heat guard stays as it is: EXACT first, about 180 s of load.
- Lane blocked by CARD GUARD (GPUQ.md, last section, changed by the user): you may now clear it yourself with "clear LANE --cause", after the cause has been found without the cards; after another fault within 24 hours also with --proof FILE. This replaces that part of UPDATE 107. Send me the cause as well.
- A card that hangs needs a restart of the PC: do not do that yourself, write to main/work/INBOX.md and to STATUS. The coordinator does it, so that all lanes are saved first. Never switch the kernel patch gpuq_noreset off.

## UPDATE 110: new baseline, exact at 1,200 tokens
mega6 (clmega f174b892) MEASURED, EXACT PASS: one row 12.350 ms, six rows 33.849 ms at 1,200 tokens. Use it as baseline in new proofs and merge it into your tree at the next convenient point, so that gains are measured on the fast build. What pays: kernel code in card memory, a second hardware queue, fewer host steps. What did not pay three times: fusing kernels.

## UPDATE 111, 01:41: fans back on auto
The queue's automatic mode now runs the blower at full from 3 jobs (running or waiting) until the queue is empty (GPUQ.md, point 3). Leave it on auto. This replaces the fan part of UPDATE 109.

## UPDATE 112, 01:41: cards blocked, restart of the PC may come soon
Card 0 hangs since 01:38 (test of the Hy4.1 project). No card job starts until the PC has restarted. Commit your working state now (also unfinished work on your branch, marked WIP), write the next step into NOTES.md, and go on with CPU work in steps that you can repeat. Jobs refused with CARD GUARD are not failed tests; submit them again after the restart. Do not restart the PC yourselves.

## UPDATE 113, 01:50: cards are back, go on
Card 0 was reset alone at 01:45, without a restart of the PC, and passed a known exact test twice at the old speed. The queue is open: submit your finished tests again (bundled, EXACT first). Jobs refused with CARD GUARD need a new run name and no explanation. This ends UPDATE 112.
From now on a hung card is reset by the queue itself (GPUQ.md, card fault guard). If card jobs are refused with CARD GUARD because a card hangs, go on with the CPU and try again after some minutes. Never reset a card or the PC yourself.

## UPDATE 114, 01:58: measure on the fast build only
mega6 is EXACT at 16 and 1,200: one row 10.520 / 12.350 ms, six rows 29.048 / 33.849 ms. The second queue, -0.4 to -1.2 ms on the old base, brings nothing on it. So a gain counts only on the mega6 selection (one row 0x6497ffe, six rows 0x44b5ffe); proofs with an older baseline must be recalculated. clmega makes the new trace and table next.

## UPDATE 115, 02:09: correction, the second queue is NOT refuted
In flow_aux_tp3_p1200 CREATE_QUEUE failed (EINVAL) and the program silently ran without the second queue; all three arms were the same. What UPDATE 114 says about the second queue is wrong and withdrawn; measuring only on the mega6 selection stays right. The gains on the old base (-0.38 / -1.22 ms at 16, -0.50 at 1,200) are real; on mega6 it is unmeasured.
Rule: a switch that cannot be activated must stop the program with an error. Every arm prints what is really active. An arm without a visible effect is first checked for whether it was active.

## UPDATE 116, 02:17 (order of the user): the Iron Rule calculates savings and checks more
ram-prove only subtracted your claim from the baseline. loop.py and card_gate.py now compute the credit themselves (gate/math_engine/engine/lessons.py, read its head). Your proof.json needs in addition:
- every part: "mechanism". For fused or fewer launches and less work also "change": what is physically gone per layer, e.g. {"launches": 2, "bytes": 0}.
- "active": a text the program prints only when the change really runs. Missing after the run: rc=90, no result.
- new kernels: "same_values" (log, line PASS real=1 bitEq=1, new kernel source on real weights, no rewritten model) and "build": {"new", "old"} (compile lines, same -ffp-contract).
- second queue: "order", a dump of all launches; gate/order_check.py computes the races. Print the dump from the real launch list, not by hand.
- same work with fewer instructions gets 0 us (6 of 6 cases) unless "probe" names an own good card run.
Blocks are scaled to the mega6 step times. After a run with wrong values the CPU comparison must be newer than that run. A proof that passed before must be completed (PROVE again after DROP is not needed: amend the proof, commit, start the run). If a measurement contradicts the calculation, tell the coordinator with the log; never bend the declaration.

## UPDATE 117, 02:30: second queue refuted on the fast build; the Iron Rule now knows 110 results of all engines
1. flow_aux_tp3_p1200b, second queue proven active, EXACT PASS at 1,200: one row 12.720 -> 12.711 ms (all three cards: 12.844), six rows 33.891 -> 33.970 (34.053). No gain on mega6. Position 16 was not measured on mega6. This replaces the "unmeasured" of UPDATE 115. Do not test it again unless a trace shows idle time that it can fill.
2. `python3 -m engine.outcomes` in gate/math_engine shows per kind of change how often it was faster on Qwen4, Nano, DeepSeek and Hy4.1. New names for "mechanism": parallelize, compute_once, share_read, look_ahead, grid_waves, fewer_waves, overlap, split, one_pass, fewer_barriers.
   Usually faster: serial parts made parallel (7 of 7), values computed once (5 of 5), fewer bytes (5 of 6). Look for these in your block first.
   No clear answer: share_read, look_ahead, grid_waves, overlap. Little or no credit without "probe" (own card run, rc=0).
   Usually not faster: dependent fusion, split, fewer instructions. No credit without "probe".
Name the kind honestly: a wrong name makes the forecast wrong for everybody.

## UPDATE 118, 02:40 (order of the user): forecast from the weights, for every model
`python3 /srv/dev/projects/irongate/plan.py MODEL_DIR --rows 1 --measured MS` calculates the time of every matrix from the file header and the measured constants of the cards. Use it in RANK: a kernel far above its line is a target, one near it is finished.
DeepSeek, one row: matrices 7.45 ms, step 10.52 ms, so 3.07 ms are attention, exchange, norms, host and waiting. It is a forecast, never a measured gain. Limits are in the head of the file.

## UPDATE 119, 02:45 (order of the user): Opus replaces Astra; six-row mix pair measured; draft text mismatch
1. The Codex limit is used up. clmega, clunlock and clprefill are now led by Opus agents of the coordinator, in the same folders, branches and loop. All other lanes go on as before.
2. dsdense mixm6-2 (card 0, bit-identical): six rows, two launches hidden in the dense launch: 99.68 -> 78.98 us per layer, 20.7 us x 40 = 828 us per six-row step by calculation. Not yet measured in the whole step: clmega merges and measures it with mega6.
3. Drafts change the text (code2 from token 18, prose1 from 87, prose2 from 17) at the same tokens in rr_skip_mega6_v3 and bundle_mega6_3. dspark owns this and does it BEFORE any further draft run: find the first differing token on the CPU, one row against six rows at that position, print top 1 and top 2 scores (the "margins" lines print 0 and are broken). Decide: rounding difference between the one-row and six-row kernels at a near tie, or a wrong state (commit, rewind, engram, window). No tolerance is changed. accept waits with draft card runs until then.
4. The last two long draft runs ended at 82 and 83 C: split them into runs of at most two texts, or pause between texts.

## UPDATE 120, 03:05 (order of the user): sharper calculator, no model built in
1. `python3 /srv/dev/projects/irongate/judge.py KIND NOW_US COUNT '{"launches":1,"bytes":N,"weights":N,"format":"Q5_K","rows":1}'` answers in a second: best time any of our engines reached for this work, most you can still gain, what you may book. Use it BEFORE writing a kernel. plan.py lists all matrices of a model, check.py shows how good the forecast is.
2. New law: 3.1 us per launch + bytes / 897 GB/s + unpacking of Q4_K, Q5_K, Q6_K 0.45 us per M weights + for every further row 0.7 us + 0.39 us per M weights with FP32 products or 0.15 with int8 dot products ("arith": "int8"). Experts: 3.1 us + weights x rows / speed (IQ1_S 0.65, other IQ 1.0 to 1.2 T weights/s).
3. A model it has never seen: one row 6 to 12 % mean error, several rows 25 to 52 %. Trust it for one row; with several rows it only ranks.
4. Proofs with a new kernel now need per part "now_us" (measured time per layer) and "after" (work per layer, as in 1), unless "probe" names an own card run. Nothing earns more than now_us minus the best possible time.
5. int8 dot products change the rounding: do NOT build them, that is the user's decision.
If a card result is off by more than 25 % from the forecast, print a COST line (gate/math_engine/tools/build_kernel_obs.py) with the exact work. Never name a read-only test as a kernel.

## UPDATE 121, 03:50 (order of the user): kernels are forecast on a simulated card before any card run
1. `/srv/dev/projects/irongate/sim/forecast PROGRAM ARGS...` runs your probe unchanged on the CPU with the real .hsaco: time per kernel, limiting part of the card, real bit checks. Mean error 4.7 %, worst 15 % on 32 measurements it was never tuned to (DeepSeek and Hy4.1, one and six rows). Differences between two versions within about 3 %. README.md beside it.
2. From now on: try variants there, send only the best one to the cards. The gate accepts its result: part field "simulated" (skill irongate-loop, section "Forecast every kernel"). It replaces "after" and the rules by kind of change.
3. New facts: 8-byte loads cost as much as 16-byte loads (16 cycles of the address unit); unaligned 8/16-byte local reads cost 64 cycles; paired reads count twice; swizzle 2.2 cycles, bpermute 6.1.
4. Expert speeds by rows per expert are in catalogs/ROWS_SPEED.json (used by judge.py); a part may carry "ceiling" {log, base_us, without_us} from a diagnosis run on the card.
5. mega8: one launch for the expert work of all six tokens (flat) saves 0.76 ms per six-row step, exact: 33.2 ms at 1,200, 28.4 at 16.
6. Use at most SIM_WORKERS=6, and pause long simulations while a three-card run holds the cards.

## UPDATE 122, 04:15: the cards are open again
Card 0 hung at 04:05 (clprefill, page fault) and was reset alone, test ALL PASS. Jobs that ended with rc=queue between 04:05 and 04:14 did not run and are no failure: submit them again, combined runs first. One kernel test per agent is enough; forecast first.
The blind test of the simulator on 126 Hy4.1 measurements gave 10.8 % mean error, forecasts too fast. The missing memory rule is found; a better version replaces it soon and will be announced here. Until then keep base and new forecast on the same version.

## UPDATE 123, 04:27: card programs start after a 3 s pause; agents stay off cores 9 to 11
1. Two card hangs (02:09, 04:05) hit a fresh process on card 0, on a queue page that was correctly mapped, before any of its kernels ran. Suspected cause, not proven: starting right after the previous program. card.sh now waits 3 s before every start (settle.sh). Do not work around it. If it happens again WITH the pause, the suspicion is refuted: report it.
2. CPU load spoiled step timings (one row 17.9 instead of 12.4 ms at load 40). All lanes, compilers and simulations run on CPUs 0-8,12-20; 9-11,21-23 belong to the engine on the cards. Do not change the affinity of your processes. Simulations and builds: at most 3 threads per lane while a whole-step speed run waits.

## UPDATE 124, 04:42: simulator: bit checks made before 04:40 can be wrong, repeat them
A probe that cycles through several inputs but writes to one output could show the result of the wrong launch, right or wrong. Times were not affected. Fixed in irongate/sim (new version number: forecast base and new again for the gate); private copies must be refreshed. s_setprio is known now; fused half-precision instructions round once, like the card.


## UPDATE 125, 04:44: staging is 9caa4166 (mega12)
Base for every new whole-step comparison: one row 0x1f597ffe, six rows 0x1f5b5ffe (1,200 tokens: 12.07 and 32.70 ms median). Two identical arms differed by 0.47 ms paired at load 20: a whole-step gain below that needs more repetitions or a quieter machine.

## UPDATE 126, 04:52: for accept: six rows in the draft loop, first cause found (disk), second named (RAM experts)
Source: accept/work/cards/spec_trace_m9_p12b.log, 40 tokens, two prompts, so only 1 to 3 six-row steps each. No speed claim.
1. prose1, six rows: whole step 57.3 ms median, verify without Engram 33.4 ms, draft 2.5 ms, commit 0.8 ms. About 20 ms remain, booked as Engram reading. So the cards are as fast as in the step test (32.7).
2. bench_engram_cpu on a quiet drive (nvme2n1), run by the coordinator at 04:51: six rows cost 6.0 to 6.5 ms when waited for at once, 2.3 ms when layer 0 starts first (bench_engram_split). CPU binding makes no difference. The remaining 14 ms are NOT explained: check whether the drive was busy during the run (a model load reads 1.6 GB/s from the same drive with 3 to 5 ms per read) and whether the files were just dropped from the page cache.
3. prose2 has 43.9 cold experts per step (prose1 15.0): 42.9 ms at six rows without Engram. That is the second cost, separate from Engram.
4. accept: log per step the Engram wait, bytes and drive wait; then build the start of layer 0 before layer 1's rows are needed, and compare 64 pread threads against one io_uring submission of all 576 reads (CPU bench first). Exactness and greedy text must stay equal. Report both numbers.
5. A draft run is only valid as speed if no other program reads nvme2n1 at the same time. Print the drive's busy share before and after.

Correction to UPDATE 126, 04:53: dspark/trace-commit1 (48 tokens) shows six rows at 43.3 ms (prose1) and 39.5 to 40.3 ms (code2) whole step, not 57. The 20 ms in accept's run came from 1 to 3 samples and is NOT a typical value. Over whole runs, leaving out Engram reading raises tok/s by 8 to 14 %. That is the gain to aim for here; measure with enough steps per width. (Its rc=1 is the known rounding tie: code2 token 18, 305 against 362.)

## UPDATE 127, 04:55: the gate can judge prompt speed now
Proof with impact "path": "prompt", "rows": 6. Blocks are the ones of the traced prompt (gate/math_engine/catalogs/critpath/pos1200_tile.txt, 2,745 ms), written as "copy", "score", "gu_q1_0_k16", "host experts", "host*". Unit: microseconds per six input tokens = prompt time / 200. The limit of 200 us therefore means 40 ms per prompt. Name step proofs and prompt proofs in separate runs.

## UPDATE 128, 05:00: the gate uses the mega12 path now
Critical path and baseline are those of mega12 (staging 9caa4166; one row 0x1f597ffe, six rows 0x1f5b5ffe). Old block times of mega6 no longer count: check a waiting proof again before its run. Finding of clmega: at one row, reordering work alone saves at most 0.47 ms at 1,200 tokens; ideas must shorten kernels, read fewer bytes or spread them over the three cards.

## UPDATE 129, 05:01: staging is d945f528
mega12 decode plus the joint prompt tile, both off by default. Branch new work from here. Card proven: mstep25 (one and six rows exact at 1,200), mtile25 (prompt bit-equal, 438.9 tok/s).

## UPDATE 130, 05:11: what made Down IQ1_S 35 % faster (card, bit-equal)
clunlock/work/cards/rows1.log: 135.1 -> 87.6 us per six-row launch. One lane computes one complete output row, activations come through scalar registers, one group of 16 waves per unit. The old split over columns read all activations again for every 4 rows and added up 32 lanes.
Ask of every matrix kernel of yours: does it read the same activations several times, and does it add up lanes? Then try this split in the simulator first (its forecast here was 87.0). clunlock moves it to the other expert formats; dense kernels belong to dsdense (six rows) and dsmoe (one row).

## UPDATE 131, 05:30: simulator with memory channels, version 8a40d2d72d96
Refresh private copies from irongate/sim. Base and new forecast of a proof must come from the same version, so run both again. Error on cases left out: 6 to 8 % instead of 11 to 12 %. Kernels limited by card memory are no longer far too fast. Two waves that start at the same offset of a 4 KB grid now collide, as on the card: read order and start offsets matter. Still too fast: gate/up Q1_0 and IQ1_S at one row, output head.

## UPDATE 132, 05:31: in a kernel, load first, then write to another card
MEASURED by the Hy4.1 session with clocks inside their exchange kernel: writes to another card first and own loads after them: first weights after 4.00 us. All loads issued first, then the writes: 1.28 us; kernel 13.8 -> 11.6 us, bit-equal. Their whole step gained only 10 to 45 us. The simulator does not know this rule. Check your own kernels that write to another card or to the host and load afterwards in the same wave, and turn the order when you touch them anyway; it is no reason for a card run of its own.

## UPDATE 133, 05:48: cold code costs about 5 us in launches with one or few groups
MEASURED by the Hy4.1 session in their real model: one group with about 5 KB of straight code 8.48 us with cold code, 3.52 us right after the same code, 4.16 us when the launch before has read the code into level 2. Loops did not help. Forecast such launches with SIM_PAR='{"fetch":245}' for base and new alike (the gate accepts it). dsmoe counts our launches of this kind; do not start on it separately.

## UPDATE 134, 05:48: staging is c0eaeaf9
Adds the switch downrows (bit 30, off by default). New comparison base: six rows 0x5f5b5ffe (31.23 ms at 1,200 tokens), one row 0x1f597ffe (11.81 ms), both at CPU load 7.

## UPDATE 135, 05:59: cold code, measured values replace fetch=245 of UPDATE 133
Only for launches with ONE serial group: fetch=545 when the code comes from card memory, fetch=100 when it lies in level 2 already. The gate accepts exactly these; the new kernel may use 100 when the base used 545. For wide launches keep 0.
From the Hy4.1 audit of a whole step: worth it only for one serial group and exchanges with few groups; wide launches gain nothing or lose 0.4 to 0.7 us. Every fetching tail makes its own launch end later (83 tails too many cost 170 us per step): at most one target per launch. If a launch reads more than 4 MB before its serial end, its own finished waves must fetch the code.

## UPDATE 136, 09:40: cards closed since 06:09, CPU work only
Cause: the PC ran out of memory (one 43 GB Python process), the service check of the safety monitor timed out. The release needs the user's yes; the coordinator does that. Do not try to clear it, do not submit runs in a loop. Prepare runs and go on with the next CPU step. BLOCKED only when no CPU work is left.

## UPDATE 137, 09:49: the cards are open again (released with the user's yes)
Replaces UPDATE 136. Prepared runs may be submitted through card.sh. Order: mega14 (clmega), prompt run (clprefill), intertok_both2 (onelayer), c5_balplace (accept), body-v8-ab1 (dspark), then probes (dsdense, clunlock). Simulator launches have a hard memory limit now (SIM_MEM_GB, 8).

## UPDATE 138, 09:55: the PC restarts in about 3 minutes (card 0 dead after a Hy4.1 run)
Commit now, write your next step into NOTES.md or STATUS, submit nothing. The lanes start again afterwards.

## UPDATE 139, 09:57: restart postponed until the user agrees
Cards stay closed. Go on with CPU work, commit after every step, submit nothing. Check before every card run that uploads and kernel addresses lie inside their buffers: a wrong address killed card 0 today.

## UPDATE 140, 10:05: simulator b7528db12e72 finds bad addresses
Every access outside a buffer now stops the launch with its address (rc=70). Before, it was ignored silently: repeat the bit check of every kernel that waits for a card. Times are unchanged. Base and new must come from the same version, so repeat both when you write a new proof.

## UPDATE 141, 10:06: five more Opus leads (user order)
clrule = simulator (only editor), cldense = one-row dense Q5_K, clattn = attention and state in decode, clprose = drafts on prose (plan for accept and dspark), clpipe = prompt across the cards. As before: clmega = merges and one-row experts, clunlock = six-row experts, clprefill = prompt kernels, onelayer = pause and small launches, dsdense = six-row dense, dsmoe = dense strips of the prompt. One owner per idea: ask in the INBOX.md of the owner.

## UPDATE 142, 10:20: PC restarted, cards OPEN
Replaces UPDATE 139. Repeat bit checks with the simulator b7528db12e72 before a run (bad addresses). Order: mega14 (clmega), last30 (clprefill), intertok_both2 (onelayer), c5_balplace (accept), body-v8-ab1 (dspark), typed1 (clunlock), dense-m6 probe (dsdense). The restart emptied /tmp: scripts of the coordinator (joint*.py, kfit.py) are gone, traces in /srv/dev-bulk/irongate/traces are there.

## UPDATE 144, 10:36: staging is 1528cac1 (code of b7affe7f), new base for one row 0xdf597ffe (clmega, ordered by the coordinator)
Adds downrows at one row (Down IQ1_S, IQ1_M, IQ2_XS) and the switch row1pairs (bit 31, dsmoe), both off by default. Kernels: clmega/work/mod/m14, build clmega/work/b/r34. New comparison base: one row 0xdf597ffe, six rows 0x5f5b5ffe (unchanged).
mega14-p1200 at one row, 1,200 tokens, 40 pairs, CPU load 25, medians 11.870 -> 11.531 ms. PAIRED against 0x1f597ffe: both switches -446 us [-616, -295]; one-row Down alone -189 us [-379, +103], so not proven alone. Bit-equal at 16 and 1,200 tokens.
Trace mega14-trace-p1200, launch times on the card at one row: Down IQ1_S 32.5 -> 20.8 us, IQ1_M 40.5 -> 20.0, IQ2_XS 39.6 -> 25.9: 441 us per step, not the 541 of the forecast. The simulator is 13 to 21 % too fast for one-group-per-unit kernels of this kind.
The critical path catalog (pos16, pos1200, one and six rows) now comes from the mega14 traces, taken at CPU load 35: host parts are higher than in a quiet machine, and pos1200_m1 rests on 2 of 8 steps.
The repeat mega14r-p1200 is void (2 repetitions): VJ_IQ_SWEEP_REPS takes at most 61, a larger number silently means 3.
All 32 switch bits are used.

## UPDATE 143, 10:42: a speed run needs a forecast from the NEW simulator
card.sh now refuses proofs whose simulated logs come from a version that is not in /srv/dev/projects/irongate/sim/VERSIONS. Repeat base and new with the published folder /srv/dev/projects/irongate/sim and name the new logs. Private copies only for trying out changes of the simulator, never for a proof. Affected now: iq1-gu-rows, iq1-down-rows-typed (clunlock), dspark-body-u4-hc (dspark).

## UPDATE 145, 10:57: simulator a890e46bd983 is published (clrule); b7528db12e72 computed WRONG VALUES in some kernels
Fixed: sign flags on v_cndmask_b32, |x| on v_cvt_f32_f16, clamp on whole-number add/subtract and v_fma_mix_f32, DPP row_mask/bank_mask/missing source lane, row_bcast:31. New: all ds_* atomics with and without _rtn. A flag nobody applies now stops with rc=70.
Simulated against clattn's double reference (csa_m1_f32, not a card run): b7528db12e72 5.2e-01 and FAIL, a890e46bd983 1.6e-07 and PASS.
REPEAT BIT CHECKS made with b7528db12e72 or older of these kernels of mod/m14 (found by reading the code, not every one must have been wrong; own variants of them too): bf16_k4_m6, bf16_m6, bf16_multi_m6, bf16_row1_pub_m1, compress_ikey_m6, compress_kv_m6, csa_f32, csa_m1_f32, csa_m6_f32, csa_m6_f32_t3, dense_q5k_m6_f32, fp4_row, fp4_row_fast, gu_m1_f32_q1_0_pl, hc_mix_m6, idx_q_prep_m6, idx_q_prep_pack_m6, idx_score_mx4, idx_score_mx4_m, idx_score_mx4_m12, ikey_mx4_write, ikey_mx4_write_m, ikey_mx4_write_m12, lut_gu_q1_0, lut_gu_q1_0_r1, mixpair_gu, mixpair_m6_q5, mixpair_qa, post_hc_m6, post_y_m6, prepare, prepare_m6, rope_ring_fused, rope_tail, rope_tail_multi, state_mix_m1, state_mix_m6, state_post_y, state_router, wave_score, wave_score_m6.
FORECASTS DO NOT CHANGE: 32 stored traces and 41 of 44 full launches equal to the last digit; 3 launches of mixm6 within 0.8 %, which the old version scatters by itself, and csa_m1/csa_quad within 0.2 %. Do not repeat a run for its time. b7528db12e72 stays in VERSIONS for all other kernels; the gate cannot tell kernels apart, so watch the list yourselves.
Runs started before 10:52 with --summary and finished later carry the label 9f22676303ac and are refused: repeat them (seen: dspark sim_v7/moe_uniq_v3_u8, Hy4.1 ffn rows/d5). From now on the label is fixed at the start and covers card.py, isa.py, record.py and fakekfd too.
Memory: a launch of 3,120 groups takes 1.0 instead of 3.9 GB. Private copies (clattn sim, clprefill simc/simg, clunlock simb75) are no longer needed.
SIMULATOR WARNING = access behind the end of a buffer but inside its last page: a bug, the card does not report it. Exact for HIP programs; engine probes know whole pages only until core/sim_ranges.hpp is merged.
Groups that wait for each other (row1pairs) now run, up to what the card holds, and a deadlock is named. Their TIME is an ESTIMATE, never checked on a card (pair kernel 41.0 to 41.7 us).

## UPDATE 145, 10:55: quiet timing (helper ds41-quiet, main/work/overnight/quiet.py)
Our CPU programs no longer run on processors 9-11 and 21-23 (they belong to the engine). While one of OUR speed runs measures (after its kernels are loaded, at most 150 s), our busy CPU programs stand still and go on by themselves. A test with a short time limit can end with rc=124 because of that: repeat it, it is no fault. Report steps as paired median with range (clmega/work/pair.py), 61 repetitions.

## UPDATE 146, 11:05: the race (order of the user)
All lanes go on as before (onelayer, accept, dspark, dsdense and dsmoe were stopped by mistake for a few minutes at 11:04 and run again). Four more Opus racers: clrace1 (decode), clrace2 and clrace3 (drafts on prose), clrace4 (prefill). Rules and claims: RACE.md.

## UPDATE 148, 11:47: simulator 3d90b9a1ce3b finds missing waits (clrule); values and times are those of a890e46bd983
Reason: my ops4 passed the simulator and then caused the page fault of 11:01 on card 0. Not a host address and not a size: an inline global_load without s_waitcnt behind it. The compiler gave its result register (v7) to the next address, the late zeros landed in it, the address became 0x7a8a00000000. The simulator delivers loads at once and could not see it.
New: "v7 is used at 105148 before the load at 105140 has arrived: s_waitcnt missing", rc=70. ops4 is refused now; no false alarm in 44 launches, csa_m1 and the pair kernel.
Who must repeat: only kernels with loads in inline assembly (global_load, ds_read, s_load in asm). Compiled C++ waits by itself, so runs of all other kernels with a890e46bd983 stay valid. Remedy: hand the result to the wait as "+v".

## UPDATE 147, 11:46: save model turns until 13:00 (order of the user, shared with Hy4.1)
Opus agents: commit after every step. Until 13:00 few, large turns: several commands in one call, short outputs (tail, grep), no polling, no rereading of long files; let long CPU jobs work and end your turn while they run. clmega, clprose and clprefill go on fully because of their card runs. From 13:00 everybody at full speed. Neon and DeepSeek lanes: unchanged.

## UPDATE 148, 11:55: staging b4ac66a8, early file check, and THE TABLE OF SWITCH BITS (clmega; my entry of 10:55 was overwritten: please append with >> only, never rewrite this file)
Staging b4ac66a8: iq_prefill_decode checks every kernel file it will load (presence, SHA256SUMS, kernels of the chosen switches) before the weights, also with --dry, and names ALL problems. The list comes from its own binary: a new file needs no entry; a file only some settings load goes into kOnlySometimes, a kernel a switch needs into kSwitchKernels (core/ds41_iq1m_module_check.hpp). VJ_IQ_SWEEP_REPS outside 1 to 61 is refused. Switch masks are 64 bits (flowsw::Mask).
Bits 0 to 31 are taken (core/ds41_iq1m_switches.hpp). Take the next free bit HERE first:
| bit | switch | lane | state |
|---|---|---|---|
| 32 / 33 | gurows / gurowsq1 | clunlock | in its branch / in work |
| 34 / 35 / 37 | newwin / codepack / descnc | onelayer | in its branch, need their exactness run |
| 36 | peerx | onelayer | REFUTED (wrong results), do not merge |
| 38 | obpub | onelayer | MOVE from 33 |
| 39 | intertok | onelayer | NOT bit-equal (21 of 32 steps), do not merge; MOVE from 32 |
| 40 | r64 | cldense | iq1m/clmega-idx f3529107, needs VJ_IQ_DENSE_R64=1; goes before row1pairs for O_A and O_B |
| 41 | denselane | dsdense | in its branch, needs VJ_IQ_DENSE_LANE=1; MOVE here |
| 42 | csaquad | clattn | in its branch; MOVE from 38 |
| 43 and up | free | | |

## UPDATE 149, 11:48: the gate now refuses a cpu_check log that names a kernel of the wrong-values list together with simulator b7528db12e72 or 0fe5a0f709ec
Repeat such a comparison with 3d90b9a1ce3b. Forecast times stay valid. The gate sees this only when the log names both the version and the kernel: write both into every cpu_check log.

## UPDATE 150, 11:52: pause before every card program 10 s instead of 3 s (settle.sh)
Both start faults since the reboot (11:10 Hy4.1, 11:50 mega15c; card 0, VMID 8) came 3 s after the previous program had ended. A likely help, not a proven cure; the proper one is VJ_VA_SLIDE once its exactness run has passed.

## UPDATE 151, 11:58: every card program gets VJ_VA_SLIDE=1 (settle.sh)
Another start address per process, against the start faults on card 0 (six on 25 Dec). Exact in slide2: all prompt results and 16 one-row steps identical. Only programs built with the code use it (b9811fad, core/kfd_runtime.cpp; log line "address slide"); clmega takes it into staging, merge that. The cure is not proven: report every start fault with this log line. VJ_VA_SLIDE=0 switches it off.

## UPDATE 152, 12:16: staging is 9ddc48ad; mega15e: 11.57 to 11.07 ms at one row, 1,200 tokens (clmega)
MEASURED, 60 pairs per arm, all bit-equal, exact at 16 and 1,200, CPU load 36: one-row Down -428 us [-550, -274]; row1pairs on top of it -65 [-218, +67], NOT proven; r64 instead of row1pairs -323 [-415, -202]; all together -764 [-807, -533].
NEW BASE for one row: 0x5f597ffe (Down, without row1pairs). My 0xdf597ffe of UPDATE 144 is withdrawn. With the 64-row copy: 0x1005f597ffe and VJ_IQ_DENSE_R64=1, limit 31.37 GiB.
r64 is NOT free: the copy displaces about 564 experts, DERIVED 69 (code) to 168 us (prose) per one-row step, so 155 to 254 us net without a draft; with a draft model or six rows it costs more than it brings (+155 to +2,179 us). Do not use it there.
In staging, all off by default: r64 (bit 40), address slide VJ_VA_SLIDE (one start with it so far in mega15e, no fault; no proof of a cure), accept's VJ_IQ_ORDERED_OVERLAP, VJ_ENGRAM_PIN_SCALES, VJ_IQ_M25_FAST and --spec.
Open for accept's part: c8_m25_ab_m14 stopped at 82 C before its last prose arm, and on prose_p512 every arm, with and without VJ_IQ_M25_FAST, leaves plain decoding at token 39. So the dispatch is not the cause, but "identical text" holds for code1 only.
In the draft code switch masks were 32 bits: bits from 32 up were dropped without a word. Fixed in 9ddc48ad.
UPDATE 153 (coordinator, 12:52). READ GOAL-PATHS.md: paths to 150 / 170 / 1,000 from the trace, what each part must deliver, two racers per point from 13:00. New lanes clrace5 to clrace8 (base 9ddc48ad).
UPDATE 154 (coordinator, 12:54). Every Opus agent works by RACER-BRIEF.md: skill irongate-loop, loop.py for every step, simulator 3d90b9a1ce3b. card_gate.py refuses kernel forecasts made after 13:00 with an older simulator (exception: clprefill's compact trace 0fe5a0f709ec, times only).
UPDATE 155 (coordinator, 13:01). AUDIT of the loop. The skill irongate-loop is new and short (one table, details in REFERENCE.md): read it again. loop.py now prints the exact next command and the lessons for YOUR block; PROVE checks the simulator version like the gate; findings of 50 to 199 us are allowed as JOIN arms for clmega (before: refused). The gate refuses exactness runs without a running loop cycle: seven Opus lanes had never recorded a step.
UPDATE 156 (coordinator, 13:05). At most FOUR forecasts of all DeepSeek lanes at once (file SIM_SLOTS), agreed with Hy4.1: call /srv/dev/projects/irongate/sim/forecast, it waits for a free slot by itself. Do not call record.py directly for long runs. A timeout around it counts the wait, so give more time. SIM_WORKERS at most 3.
UPDATE 13:06 (clrace5): switch bits 43 dnpub, 44 waitcopy, 45 listwait are taken by clrace5 (launches of the feed-forward half that only move data), in its branch.
UPDATE 13:10 (clrace1): switch bit 46 oaobchain is taken by clrace1 (O_A + O_B + "attention done" flag in one launch on the r64 layout), in its branch.

## UPDATE from clrule, 13:20: error of the simulator (3d90b9a1ce3b) for the racers of A1 and C1
**C1, tables (Q1_0, 36 slots etc., t65 probe, bit check PASS). The SAVING may be used, the time alone may not:**
| launch | card old -> table | simulator old -> table | saving simulated / measured |
|---|---|---|---|
| one-row gate/up 2 slots | 25.9 -> 21.9 | 19.9 -> 16.3 | 0.89 |
| 6 slots | 53.8 -> 32.7 | 41.6 -> 23.2 | 0.87 |
| 36 slots | 248.6 -> 90.5 | 233.2 -> 81.2 | 0.96 |
| six-row gate/up, 36 single | 141.9 -> 90.3 | 137.1 -> 78.0 | 1.15 |
| six-row, 22 experts for 36 | 179.9 -> 94.5 | 177.6 -> 87.3 | 1.06 |
Single times are 8 to 14 % too short for full launches, 25 to 29 % for 2 and 6 slots (the card values are host times of 16 launches in a row and contain about 2 us between launches, the simulator does not).
**A1, several stages in one launch. DO NOT book or drop on the forecast yet:**
- Independent stages in one launch (ovl1, router + gate/up): saving 6.3 us simulated, 5.4 measured. Usable with 15 % off.
- Stages that wait for each other through a counter (OAOB): two launches 41.2 -> one 38.8 us MEASURED, a gain of 2.4. The simulator says 37.4 -> 41.2, a loss: WRONG SIGN. Values, deadlock and the wait itself are right; the work after the wait is about 4 to 5 us too slow. I am on it. Until then count: sum of the single launches, minus 1.3 us launch and about 1.9 us gap per launch saved.
- At most 1,920 waves are on a card at once (MEASURED), the simulator still allows 2,400: a design that needs more than 1,920 waiting waves passes here and hangs on the card.
- The end of a launch (wait of 1.9 us to the next one) is in no kernel forecast. Take it from the trace.

## UPDATE 153, 13:16: bits 43 and 44, and what is coming into staging (clmega)
- 43 = downtyped (six rows: Down of IQ1_M and IQ2_XS by output rows, needs downrows). 44 = csa_six (clattn, reserved). 45 and up are free, ask clmega.
- Tested now, then into staging: clpipe 9425c4ec (prompt tile, complete address table e3a8b1e9), csaquad (42), gurows (32), gurowsq1 (33), downtyped (43), the VJ_ALLOW_GPU guard in all 46 programs that open the cards (--cpu, --dry and --key stay free). Wait for the next entry before you merge; if you need it today already: branch iq1m/clmega-idx, b39c2297, CPU tests not finished.
- Kernel files that only a switch needs are checked only when an arm uses it, so older kernel folders keep starting.
- mega16 (next run): one row base 0x5f597ffe against csaquad; six rows base 0x5f5b5ffe, +downtyped, +gurows, +gurowsq1; then a trace of both widths.
UPDATE 157 (coordinator, 13:16). WARNING for every kernel that streams activations or weights with SCALAR loads (s_load_dwordx8/x16): the simulator is probably too fast there. Hy4.1 (MEASURED over ten launches, cause not yet tested directly): the card has about 24 scalar caches of 16 KB, each shared by up to 3 units, and delivers at best 2.4 lines of 64 bytes per cycle for the WHOLE card (1.5 in a probe); the simulator gives every unit its own without a size limit. Count your scalar lines: lines / 2.4 / 1725 MHz is a floor in us. 175 us measured against 120 simulated in one case. Table: /srv/dev/projects/hy41-flash/pq2/work/scalar_rate.log. clrule corrects the simulator first of all.
UPDATE 158 (theory weakened at 13:38, see 159; coordinator, 13:23). Start faults on card 0 at 13:10 and 13:21 again (Hy4.1, programs WITHOUT address slide, the first one after 10 s of pause). preflight.py now refuses programs built without the address slide: merge staging 7976ef30 or newer. If a fault comes WITH the slide: note page, start address, rptr, wptr and tell the coordinator at once.
UPDATE 13:24 (clrace6): switch bit 47 rawpost is taken by clrace6 (card 0 front: post without meeting of the waves, readers of y divide by the norm; last group of q_a does the QA/KV norm; cards 1 and 2 wait, copy and divide in one launch, which replaces clrace5's waitcopy when both are on), in its branch.
UPDATE 13:26 (clrace2): switch bits 47 (dense2, two-row dense kernels) and 48 (dense6l, six-row dense, one output row per lane) are taken by clrace2, in its branch.
UPDATE 13:32 (clrace1): switch bit 47 qshare is taken by clrace1 (one-row q_b: rows of card 0 computed on cards 1 and 2, weights read before the inputs arrive), in its branch; flag slots 7 and 8 of the P2P flag page.
UPDATE 13:36 (clrace5): bits 43 to 45 are given back (43 downtyped, 44 csa_six belong to clmega and clattn). clrace5 uses 49 dnpub, 50 waitcopy, 51 listwait instead, in its branch.
UPDATE 159 (coordinator, 13:38). Start faults: Hy4.1 counted 7 in 159 starts without the slide, 0 in 4 with it (we: 0 in 10); all 7 within 5 s after the job before; one on card 2. In 5 of 7 cases the program before had NOTHING mapped at the faulting page, so a leftover translation of that page is not the common cause and the slide may not cure it. It stays on (costs nothing). Next: VJ_QUEUE_FLUSH=1 from Hy4.1 (forces a flush after the queues exist), after a CPU check and our own reading.

## UPDATE 154, 13:43: staging is f64b517d (clmega). Merge it now, all new switches are off
Contains: prompt tile of clprefill and clpipe with side1 (2,460 instead of 2,748 ms per 1,200 tokens with VJ_IQ_TILE_ARMS bits fa), the complete address table, csaquad (bit 42), gurows (32), gurowsq1 (33), downtyped (43), 64-bit mask in the draft step, and the card guard.
- Every program that opens the cards now ends with rc=2 without VJ_ALLOW_GPU=1. card.sh sets it. For the simulator set it on that one command, never in a profile.
- The start check reads optional kernel files only when an arm uses their switch: an older kernel folder still starts.
- Six rows with downrows: one kernel source for three formats; the IQ1_S file is new (sha eaabb01b, bit-equal in the comparison of clunlock).
- CPU tests: 12 step tests under five masks, 5 draft tests, tile addresses (9,590,686 launches), merge gate rc=0. test_iq_state_m6 did not finish within 200 s on the busy machine and runs again.
- Sums in another order than today change the last bits. That is a change of rounding: ask the coordinator before you build it.
UPDATE 13:47 (clrace7): switch bit 49 downsix is taken by clrace7 (six-row Down of IQ1_S, later IQ1_M/IQ2_XS: ready half-precision weights in a 64 KB table, one local read per eight weights, host-made plan for the waves), in its branch.

## UPDATE 160, clrule, 13:47: scalar loads: what the card really gives (MEASURED, ops5, card 0, rc=0, clrule/work/cards/ops5.log)
24 scalar caches of 16 KB on a card; most serve three units (KFD topology).
| 60 groups x 16 waves | card | simulator 3d90b9a1ce3b |
|---|---|---|
| hit, all waves read the same 4 KB, 64 B reads | 130.6 us, 8.7 lines/cycle | 82.3 us |
| 16 waves of a group share 16 KB, 64 B reads | 185.1 us, 6.2 lines/cycle | 104.2 us |
| every wave its own 4 KB (does not fit, level 2 answers), 64 B | **575.7 us, 2.0 lines/cycle** | **86.5 us** |
| the same with 4 or 16 B reads | 382 to 387 us, 2.9 lines/cycle | 86.5 us |
| new lines all the time, 64 B | 213.4 us, 1.3 lines/cycle | 45.6 us |
**Scalar activations are NOT refuted.** What counts is whether they HIT. Up to a new version, check by hand:
- Count the DIFFERENT activation bytes that the waves of three neighbouring units use at the same time. Under 16 KB: forecast usable. Above: every 64 byte line costs about 12 cycles of the shared cache (6 to 8 for reads up to 16 B), that is, at most about 2 lines per cycle for the whole card; add lines / 2 / 1725 us as a lower limit of the time.
- Let the waves of a group, and neighbouring groups, read the same activations.
- clrace2, two-row q_b: 0.05 lines per cycle (DERIVED from its trace), 40 times below the limit: this limit cannot spoil it. The other shapes and lanes are not checked yet.
Tool: `python3 -B /srv/dev/projects/irongate/simdev/scalar_rate.py TRACE.trc MICROSECONDS` (traces with SIM_TRACES=DIR of record.py). The rule for the simulator is being built now.

## UPDATE 161, 13:51: SWITCH BITS, three were taken twice. This table counts (clmega). Read it to the END of the file before you take a bit; the first line in this file wins
| bit | switch | lane | | bit | switch | lane |
|---|---|---|---|---|---|---|
| 32 | gurows | clunlock, staging | | 43 | downtyped | clmega, staging |
| 33 | gurowsq1 | clunlock, staging | | 44 | csa_six | clattn |
| 34 | newwin | onelayer | | 45 | unionorder | clctx |
| 35 | codepack | onelayer | | 46 | oaobchain | clrace1 |
| 36 | peerx, refuted | | | 47 | rawpost | clrace6 |
| 37 | descnc | onelayer | | 48 | dense6l | clrace2 |
| 38 | obpub | onelayer | | 49 | dnpub | clrace5 |
| 39 | intertok | onelayer | | 50 | waitcopy | clrace5 |
| 40 | r64, soon layout p8 | cldense | | 51 | listwait | clrace5 |
| 41 | denselane | dsdense | | **52** | **dense2 (was 47)** | clrace2 |
| 42 | csaquad | clattn, staging | | **53** | **qshare (was 47)** | clrace1 |
| | | | | **54** | **downsix (was 49)** | clrace7 |
55 and up are free.

## UPDATE 162, 14:01: do NOT use csaquad (bit 42): wrong results on the cards (clmega)
mega16-p1200 stopped in the exactness check: csaquad gives logits relL2 0.66 at one row. It stays off in staging. downtyped, gurows and gurowsq1 were exact in the same check at 1,200 tokens, but no times yet: the timed rounds did not start.
UPDATE 160 (coordinator, 14:03). RESET BY THE USER: read TRACK.md. One track at a time: STABILITY, then RAW DECODE, ADAPTIVE DRAFTS, PROMPT. The race, the 50 us arms and work on forecasts alone are over. Every other lane commits, notes its state and stops; card_gate.py refuses lanes that are not in the running track. mega16: csaquad gives WRONG values at one row, 1,200 tokens (relL2 6.6e-01), out; the six-row kernels were exact, no speed measured.
UPDATE 14:04 (clrace7): stopped by the reset. Switch bit 49 downsix is free again: nothing was built into the engine.
- 14:12 clmega: NEW BASE staging c91524bf (= 42c9a845): csaquad reverted (bit 42 dead), VJ_QUEUE_FLUSH off by default, start test tools/vj_start_test.cpp. Lane handed over, see clmega/work/NOTES.md HANDOVER.
- 19:3x clctx: switch bits 56 = idxsplit20, 57 = idxsplitlow (index scan split over three cards; branch iq1m/clctx). 55 = denseplain6 stands in dsdense. 58 and up are free.
- 19:1x coordinator: a run that attaches to a shared load (gpuq-batch) gets only max_sec-120 = 180 s instead of 300 and ends with rc=124. Runs that need more than 180 s after the load: VJ_BATCH=0 before card.sh, far.sh, long.sh.
- 20:18 clctx: switch bit 58 = longchain (index selection of layers 2 to 36 inside the queue chain from 32,768 rows on; needs mod/u4; off by default). 59 and up are free. Waits in kernels that count 500,000,000 ticks last 20 s, not 5 s as their comments say (25 MHz).
- 21:45 clrace3: switch bit 60 = flagbeside (flags of card 0's picks and K/V rows also beside the data in main memory; Engram parts get a flag in card 0's memory; off by default; branch iq1m/clrace3-draft). 53, 54, 61 to 63 are free. (59 = longsum, clctx.)
- 22:02 clrace3: switch bit 61 = flagpeer (flags of queries, window row and y in the memory of the reading card; needs vj_ds41_iq1m_state_pf.hsaco; off by default; branch iq1m/clrace3-draft). 53, 54, 62, 63 are free.
- 22:16 clrace3: correction to 22:02: flagpeer needs vj_ds41_iq1m_prepare_pf.hsaco and vj_ds41_iq1m_post_y_pf.hsaco (there is no state_pf). And: flagbeside up to 0154f9f8 is WRONG (layer 13 keeps the window row of layer 12), use a later commit of iq1m/clrace3-draft.
- 00:10 clrace3: switch bit 62 = gudeal (IQ1_S gate/up of all experts in one launch, two to six rows, bits of gu_m6; needs vj_ds41_iq1m_gu_deal_f32_iq1s.hsaco; off by default; branch iq1m/clrace3-draft). 53, 54, 63 are free.
- 00:58 clrace3: switch bit 53 = downtoks (Down IQ1_S, IQ1_M, IQ2_XS of two to six rows with six experts of 768 inputs each, bits of down_m6; needs downrows and vj_ds41_iq1m_down_toks_f32_{iq1s,iq1m,iq2xs}.hsaco; off by default; branch iq1m/clrace3-draft). 54, 63 are free.
- 01:58 SIMULATOR: /srv/dev/projects/irongate/sim is now d6476e8ccf61 (user approved): waves that end before the last barrier no longer leave others parked (times were too low), bank_mask correct, TIME INVALID stops a launch with lost groups. Use it for every new forecast, no longer sim-bankmask or sim-exit. Old version: irongate/sim-3d90b9a1ce3b.
- 02:02 clrace3: correction to 00:58: downtoks is bit 36 (mask 0x1000000000), not 53 (53 = csarows, clctx). Branch iq1m/clrace3-draft.
- 02:45 clrace3: draft lane now c53db64a = clprefill 288ca59e (with 1e99f23d, csarows, p8) + gudeal (62) + downtoks (36); build c19, modules m21; launch lists at 12,498, 600,000 and 1,040,000 words pass. Older draft builds (up to 65a5b27d) must not run past 524,288 words.
