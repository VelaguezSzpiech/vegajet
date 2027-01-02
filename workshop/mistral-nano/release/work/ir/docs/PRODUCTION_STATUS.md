# DeepSeek-V4.1-Flash on this PC: status and road to production
Written 2026-12-21 23:35. This is the one place to start. [V] = checked at the source by the coordinator, [A] = reported by an audit agent, not re-checked.

## Where it stands
Not production-ready. The engine runs and has a real HTTP server, but answer quality is almost unmeasured, tool prompts differ from DeepSeek's format, and nothing keeps the server running.

Speeds: see `BENCHMARKS.md`, the only table to quote. Raw decode today: 66 tok/s measured in the live engine; 115 tok/s measured in the test engine `math_engine_workers/w19_verify_fast/frozen/fb8f70db` (22 Dec 2026), not yet moved to the live engine. The live engine also has two output faults, described in `BENCHMARKS.md`.

**Update 22 Dec 2026, about 14:00:** the newest test engine is `math_engine_workers/w22_final` (measured results in `BENCHMARKS.md`, section "Final test engine"). It is not the live engine. Start script: `final_merge.sh`. Raw decode above 512 tokens of context is fixed and measured up to 3,083 prompt tokens, and the prompt cache is cleared for use. The wide prompt path is switched off until its heat pause holds at 1,600 and 3,400 tokens. Moving this engine to the live setup is the owner's decision. The live engine still has both faults named in `BENCHMARKS.md`. Its speeds above 512 tokens of context should be measured too.

## What the setup can and cannot do today
| | Works | Does not work yet |
|---|---|---|
| Chat and code | Runs, streams, answers looked sensible in spot checks | Quality against the original barely measured |
| Speed | 66 raw, 76-132 with guessing ahead in the bench | The server runs at 52: guessing ahead is off there |
| Tools | API accepts tools and parses calls | Prompt text differs from DeepSeek's; never tested live |
| German | Not blocked | Never tested; expert selection saw no German |
| Long documents | Server accepts up to 1M tokens | Slow to read (about 19 s for 3.4K); 8K+ never timed or checked |
| Several users | One request at a time, others queue | 4 at once failed its test |
| Temperature | Always picks the likeliest word | Setting is ignored |
| Q2 | 34% faster raw | Quality unknown; no guessing ahead or fast prompt reading with it |
| Bigger model | - | Card memory is nearly full (29.7 of 30.2 GiB per the audit), so keeping more experts needs Q2-sized savings |
| Always on | Starts by hand | No service, no automatic restart, no app connected |

## To do, in order
### 1. Trust the answers
- Production T3 was compared with the original on only 16 token positions: KL 0.208, top-1 15/16. The project's own loosest limit is 0.035. [V] The pack keeps 6,248 of 15,360 routed experts, chosen on 16,384 calibration tokens (64 windows). Decoded and searched: no umlauts and no common German words in them. [V]
- **So Q2 against T3 is only half the question.** Measure T3 AND Q2 against the original over >= 4,096 tokens, including German and tool use. [A: about 1.5 h]
- Then a short task suite: 50 coding/maths/tool tasks, 20 German prompts, needle test at 32K and 128K. Scripts listed in the audit exist, except the German set.
### 2. Fix the chat format (CPU work, no cards needed)
- The tool prompt text differs from the official `encoding.py` TOOLS_TEMPLATE. [V] Earlier reasoning is dropped even when tools are present, and a user message after a tool result gets its own marker instead of being merged; the official encoder does the opposite in both cases. [V, by reading both; effect on answers unmeasured]
- `max_tokens` defaults to 256, which cuts off thinking answers. [V] Temperature is accepted but silently ignored (always greedy) unless `VJ_DS41_SPEC_SAMPLED` is set, and with the fast head that then returns an error. [V]
### 3. Make the server fast
- `serve` leaves lossless speculation off unless `VJ_DS41_DSPARK` is set. [V] Measured through HTTP: 51-52 tok/s on all four prompts, one run each; the bench reaches 76 on prose and 132 on code. [V, recomputed]
- Long prompts: 297 tokens 1.4 s, 1,295 tokens 6.7 s, 3,427 tokens 18.9 s (181-218 tok/s). [V] No 8K or longer timing found. Reusing the earlier conversation matters more for agent work than decode speed. [A]
### 4. Keep it running
- Sleep or a card reset wipes card 48's fix (`pp_features` must be 0x18c0e2xx). [V for sleep; for resets it fits the timing of every trip since 18 Dec but is not proven] The desktop's automatic sleep on mains power is already off; what requested the two sleeps (20 Dec 23:31, 21 Dec 17:22) is not known. Needs: sleep blocked or the fix re-applied after it, a check before jobs start, and safe re-apply.
- An unclean engine exit leads to GPU reset, then card 0c "telemetry loss", then a stop. All 7 card 0c telemetry stops since 18 Dec came 5-15 s after a reset of card 45 or 48, followed by a reset of 0c. [V, kernel log] Why the engine exits uncleanly is not proven.
- **Likely trigger of these resets (found 21 Dec 23:37).** Every reset since 17 Dec 23:49 starts with `Queue preemption failed` / `Failed to evict process queues`: Linux wants to move memory the engine shares with the cards, the driver must pause the card, and with `cwsr_enable=0` it cannot within 9 s. The engine calls `mlock` to prevent this but ignores the result (`core/kfd_runtime.cpp:1056`), and card jobs may lock only 8 MiB [V, read inside a gpuq job]. Free memory is often under 1 GiB (the rest is file cache), so the kernel moves memory a lot. The chain fits but is not proven. Fix applied 21 Dec 23:39 with the owner's OK: card jobs now get `LimitMEMLOCK=infinity` (checked inside a job: unlimited). Whether it stops the resets is still being tested. Still to do: make the engine report a failed `mlock`.
- Quality test run 1 (burst version) died this way: card 45 reset at 23:35:01 after 768 of 4,096 T3 tokens. Kept in `w7_q2_quality/aborted/`. Card 48 did not trip; its hidden sensor stayed at 110-112.
- GPU leases end after 30 min, or 6 h for a campaign. [V] An always-on server needs a service mode, a launcher, a real health check (`/health` always says ok [V]) and automatic recovery. No service is installed, and the omp, opencode and Hermes configs do not name a VegaJet port that is listening. The old launch scripts name a `recipe-d` pack that no longer exists. [V]
### 5. Raw decode towards 200 tok/s
- Production T3 15.17 ms/token (66 tok/s); Q2 11.29 ms (89 tok/s), +34%. [V]
- All four dense kernels together cost 7.2 ms, so they cannot reach 200 alone. The audit's estimate with Q2 plus every dense kernel rewritten: 160-217. [A, prediction]
- About 5.2 ms of dense work has no owner yet: combine_pair, woa, sol_chain, bridges, trunk_gemv. [A]

## Backup
`/srv/dev/projects/vegajet-ds41-backup/` (separate drive): restore tested: history opens at the live commit, binary hash matches, all 682 shader files present. Contains full git history, uncommitted change, math engine, live binary and shaders, agent reports. The branch has no remote.

## After the reboot
1. Check: card 48 `pp_features` 0x18c0e2xx, `mi50-autosetup` succeeded, `gpuq status` managed.
2. Finish the Q2 quality test if needed: `math_engine_workers/w7_q2_quality/run_all.sh`.
3. Live-test finished kernels (each lane's LIVE_TEST.md), recording predictions first and results with `iron-rule learn record`.
4. Restart the loops: `math_engine_workers/lever_loop/lever_loop.py LANE astra|neon`, one round at a time until live results exist.

## Agent results
(filled in as they finish)
- **Update 22 Dec 00:53, SILICON: all three failed on a card (slower, one with wrong output). Do not retry as written; see BENCHMARKS.md.** The same kernels take 19-24 us standalone but 31-35 us in the per-kernel engine profile. That profile run is itself slower than normal (16.8 vs 14.8 ms/token), so targets taken from it are too large. Unexplained: how much of the rest is cold memory and how much is waiting between kernels.
- **Neon, three dense kernels (w5_dense_trunk_neon): built, offline only.** `sol_csa_v2`, `shared_gu_v2`, `sol_dual_v2`, each behind its own flag, off by default. The coordinator reran the four CPU tests, the ABI check, the strict gate and the bundle checksums: all pass. [V] Never run on the cards. Predicted saving 2.1-2.4 ms/token (PHYSICS_TARGET); the Iron Rule cannot credit this kind of gain, so it did not prove it. Independent Astra audit running in `r4_audit_neon_kernels`; live test commands in its LIVE_TEST.md.

## Strategy (21 Dec 23:50, proposed to the owner, not yet decided)
- **Where "95-98%" comes from (corrected 21 Dec 23:58).** The GIGA build keeps 96.92% of the routed experts' importance score (saliency) on the 16,384 calibration tokens; Recipe E kept 94.85%. Its own recipe document says saliency does "not tell you how many problems the model will solve". The percentages for intelligence were estimated from it; no task test has been found. Measured against the original: KL 0.481 -> 0.208 (57% less) on 16 positions.
- **The trunk is not untouched.** The recovery notes say attention, shared experts and head stayed at full precision. `pack.json` shows `wq_b`, `wo_b`, all shared experts and the output head at 4 bit (from FP8/BF16). [V] Every token passes through them, so restoring some is a quality lever worth testing. Cost: about 2.7 GB in total at 8 bit, more than the free memory.
- The last recovery step (Stage 3B, training small corrections against the original) was built but never run on the real model.
- **Raw 106.71 tok/s** is quoted for Recipe D (older 3.5-bit format, 5,440 experts, too big for full context). No saved run found so far; treat as unconfirmed. If real, the format change to T3 cost raw speed.
- Q2 does not add pruning; it stores the same 6,248 experts more coarsely. In the same card memory Q2 could hold about 8,500 of 15,360 experts instead (calculated). That may be a better use than speed.
- Speed (audit predictions): T3 raw 125 if every dense and routed kernel is rewritten well, 167 at best; 200+ raw needs Q2 and near-perfect kernels.
- Order: (1) score T3 and Q2 against the ORIGINAL on the same 4,096 tokens; the T3 capture already exists in `w7_q2_quality/live/`, so only the original's run is missing. (2) If T3 is close: server with guessing ahead, tool format, dense kernels, then stop. (3) If not: reselect experts with broad text including German, test more experts at Q2.
- T3 capture finished 23:48:36: 4,096 rows, no reset, hidden card 48 sensor at most 114. First full run since the locked-memory limit was lifted.

## Q2 quality result (21 Dec 23:56, SILICON, provisional until the harness audit is done)
Q2 against T3, same binary, 4,096 forced tokens: **KL 0.228, same top choice 84.7%**. Limits: 0.035 / 96% for the loosest tier, so **FAIL on every tier**. Perplexity 4.29 -> 4.56.
| Text | KL | Same top choice | Perplexity T3 -> Q2 |
|---|---:|---:|---|
| Code | 0.108 | 89.6% | 2.36 -> 2.61 |
| Prose | 0.136 | 94.8% | 1.21 -> 1.29 |
| Technical | 0.247 | 73.9% | 21.6 -> 26.1 |
| Multi-turn chat | 0.420 | 80.4% | 5.52 -> 4.92 |
Files: `math_engine_workers/w7_q2_quality/live/raw_m1_q2_overlay/{score,evidence}.json`. No card reset or clock trip in either run.

## Test against the original (running, `math_engine_workers/w8_original_teacher`)
One card, no reboot needed. The older original-model tool was wrong past 512 tokens (it skipped the indexer) and missed two activation roundings. The corrected one matches DeepSeek's own `model.py`: whole layers 0-2 within 0.4-1.5%; attention layer 20 within 4.5% of full precision, less than DeepSeek's own 16-bit rounding (7.0%). Layers above 2 were checked for attention only (20, 21, 24).

## Model choice research (22 Dec 00:20). Nothing downloaded or decided
Labels: [M] measured by us, [P] published by the maker, [C] calculated.
- **Empty weights in Mistral 5 Flash:** 15.7% of expert neurons have an all-zero output column. [M: one expert in each of 36 MoE layers, read from Mistral's files] Others report 15.9-16.8%. [P] Nearly all sit in the first half of the layers (up to 76%). Removing them is lossless before quantizing.
- **Best small Flash:** `Mia-AiLab/...EXL3-1.75bpw`: all 512 experts, 97.17% same top choice, KL 0.0117 over 110,425 positions [P]; 101.3 GiB, too big. Empties still included. Rebuilt without them: about 82 GiB plus the draft head. [C] It must be re-quantized from the original; the existing file cannot simply be trimmed.
- **Fits as is:** `jayleaton/...EXL3-TensorFold`, 86 GiB, 15% of experts removed, 93.3% overall, 96.3% code [P]. NVIDIA engine only.
- **Full DeepSeek with RAM:** at 1.75 bpw about 10,075 of 15,360 experts fit on the cards; the other 41 GB go to RAM. About 7 of 240 expert reads per token miss the cards on the calibration text. [C from our routing data; other text will miss more] RAM read speed 53.8 GB/s with other jobs running [M]. Published 1.75 bpw quality: 82.6-93.1% same top choice.
- **Pruning evidence:** ISTA's 1017 Coder build drops half of the experts and keeps 94.8% of SWE-bench Verified and 98.7% of LiveCodeBench v6 [P]. Our build drops 59%, so this is encouraging, not proof.
- **Decision (user, 22 Dec):** stay on DeepSeek and add RAM offload, because the estimate meets the user's bar of 65 tok/s raw. All speeds here are [C], not measured. At equal software quality (650 GB/s useful, what Flash needs for 65 tok/s): 1.75 bpw about 90 tok/s, about 70 if other text misses the cards 2-3 times more often; 2.0 bpw 66-76; 2.25 bpw 40-50 with today's RAM.
- **Cheapest first build:** keep today's 6,248 T3 experts on the cards and add about 4,500 of the removed ones in RAM at 1.75 bpw (35 GB). Covers about 97% of expert picks on the calibration text instead of 87%. [C] Needs: held-out miss rate, a CPU expert kernel, and the router mask extended.
- Shared Iron Rule resealed 22 Dec 00:40 by the Nano session (adds NemoChonk specs). The learning-ledger copy in `math_engine_workers/w3_iron_rule_learning/work` is older: merge it, never copy its lock or registry over the shared one.
