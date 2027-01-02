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
