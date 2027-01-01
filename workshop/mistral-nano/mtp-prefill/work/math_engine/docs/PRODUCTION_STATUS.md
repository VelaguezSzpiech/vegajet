# DeepSeek-V4.1-Flash on this PC: status and road to production
Written 2026-12-21 23:35. This is the one place to start. [V] = checked at the source by the coordinator, [A] = reported by an audit agent, not re-checked.

## Where it stands
Not production-ready. The engine runs and has a real HTTP server, but answer quality is almost unmeasured, tool prompts differ from DeepSeek's format, and nothing keeps the server running.

Speeds: see `BENCHMARKS.md`, the only table to quote. Raw decode today: 66 tok/s measured.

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
- **Neon, three dense kernels (w5_dense_trunk_neon): built, offline only.** `sol_csa_v2`, `shared_gu_v2`, `sol_dual_v2`, each behind its own flag, off by default. The coordinator reran the four CPU tests, the ABI check, the strict gate and the bundle checksums: all pass. [V] Never run on the cards. Predicted saving 2.1-2.4 ms/token (PHYSICS_TARGET); the Iron Rule cannot credit this kind of gain, so it did not prove it. Independent Astra audit running in `r4_audit_neon_kernels`; live test commands in its LIVE_TEST.md.

## Strategy (21 Dec 23:50, proposed to the owner, not yet decided)
- **"97-98% of the original's intelligence" was never measured.** It exists only as a target in the specs and in the file name `build_98pct_iq_artifacts.py`. What was measured: the better expert selection and quantization (GIGA) cut the distance to the original from KL 0.481 (Recipe D) to 0.208, 57% less, on 16 positions.
- Q2 does not add pruning; it stores the same 6,248 experts more coarsely. In the same card memory Q2 could hold about 8,500 of 15,360 experts instead (calculated). That may be a better use than speed.
- Speed (audit predictions): T3 raw 125 if every dense and routed kernel is rewritten well, 167 at best; 200+ raw needs Q2 and near-perfect kernels.
- Order: (1) score T3 and Q2 against the ORIGINAL on the same 4,096 tokens; the T3 capture already exists in `w7_q2_quality/live/`, so only the original's run is missing. (2) If T3 is close: server with guessing ahead, tool format, dense kernels, then stop. (3) If not: reselect experts with broad text including German, test more experts at Q2.
- T3 capture finished 23:48:36: 4,096 rows, no reset, hidden card 48 sensor at most 114. First full run since the locked-memory limit was lifted.
