# Hillclimbing a measured objective with LLM agents (read 2026-12-26)

**M** = measured by the source. **O** = opinion (theirs or mine). **Fit** is always my judgement. Most numbers came through a page-summarising fetch tool, often from only the first ~100k characters; three PDFs (2608.14560, 2607.16241, 2611.33893) I searched as text. Recheck a number before building on it.

## 1. Search method

**Greedy loop, keep or discard.** Edit one thing, run a fixed evaluator, keep if better.
- M: autoresearch uses one editable file, a fixed 5-minute budget, about 12 runs/hour ([repo](https://github.com/karpathy/autoresearch)). The reported ~700 runs, ~20 keepers, 11% gain I saw only secondhand.
- M: 9 models, 20 tasks, 7 methods: at equal compute no evolutionary system clearly beat greedy or parallel greedy (4 chains sharing the best every 10 tries). Model mattered most, method second, budget least. Going from 1,000 to 3,000 tries tripled cost with no clear gain (one model, 3 tasks) ([2612.04951](https://arxiv.org/html/2612.04951)).
- M: two simple baselines matched or beat code-evolution pipelines in four domains; search space and setup mattered more than algorithm ([2602.16805](https://arxiv.org/html/2602.16805)). Plain hill sampling reached strong circle-packing results ([2609.25510](https://arxiv.org/abs/2609.25510)).
- Fails: plateaus; agents stick to incremental tweaks (§4).
- Fit: good. Default.

**Evolution, archives, islands** (AlphaEvolve, FunSearch, ShinkaEvolve, DGM, ADAS).
- M: AlphaEvolve: 23% average speedup on a tiling heuristic, 32% on an XLA FlashAttention kernel, thousands of samples; its ablations are figure-only ([2506.13131](https://arxiv.org/html/2506.13131v1)). FunSearch is the same LLM-plus-evaluator loop with a diverse program pool ([blog](https://deepmind.google/discover/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/)).
- M: DGM: SWE-bench 20%→50% over 80 iterations, about 2 weeks and $22,000 per run ([2505.22954](https://arxiv.org/html/2505.22954)). ADAS: +14.4 points on MGSM in 25–30 iterations per search ([2408.08435](https://arxiv.org/html/2408.08435)).
- M: ShinkaEvolve beat AlphaEvolve's circle packing within 150 generations; it reports that hill climbing plateaus, and that parent weighting, duplicate rejection and a bandit over models help ([2509.19349](https://arxiv.org/html/2509.19349)).
- Fit: poor. Built for far more evaluations than 3 cards give. Borrow duplicate rejection and the model bandit only.

**Reflective optimisation with a Pareto front (GEPA)**, for prompts and agent tuning. The model reads failure traces, rewrites, and keeps every candidate that is best on some instance.
- M: up to 35× fewer rollouts than RL; Pareto selection scored +12.4 against +6.1 for best-only ([2507.19457](https://arxiv.org/html/2507.19457)).
- Fails: small evaluation sets (§3).
- Fit: good for skill/prompt tuning; for kernels, keep a front only if stages or shapes conflict.

**Disagreement.** GEPA, ShinkaEvolve and DGM say diversity beats hill climbing; 2612.04951 and 2602.16805 say the gap vanishes at equal cost. O (mine): diversity pays with many distinct instances and cheap evaluations; you have one scalar per stage and costly ones. More attempts also splits: METR saw gains still rising at 300 tries ([METR](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering/)).

## 2. Screening before the card

**Multi-fidelity funnel.**
- M: proposing 4× as many kernels and measuring the top quarter by an LLM surrogate matched or beat plain search on 4 of 6 tasks at equal GPU runs; it lost by 5–7% on two ([2605.31464](https://arxiv.org/html/2605.31464)). A rung ladder cut optimisation time up to 48% against another agent ([2608.02611](https://arxiv.org/html/2608.02611v1)).
- M: on a new accelerator a static schedule estimate proved a poor ranker: predicted 6.7–14% gains delivered at most 2.7% ([2610.38329](https://arxiv.org/html/2610.38329)).
- Fails: when true gains (1.5–3% there) are smaller than model error.
- Fit: essential. O: with 6–8% mean error your simulator should reject clear losers and size big ideas, never accept. Its error on *differences* between variants may be far smaller than on absolutes; measure that on past pairs before relying on either.

## 3. Deciding that a change is real

- M: in LLM self-improvement loops, 16-item selection sets overstated held-out results by 13–20 points (256 items: 1–5); one loop reported +12.5 while held-out fell 2.2. None of the tested statistical gates beat greedy over whole runs; a larger evaluation set was the reliable fix ([2610.09239](https://arxiv.org/html/2610.09239)).
- M: the kernel loop accepted on up to 11 head/candidate pairs, z ≥ 1.64, early stop, minimum 0.5% gain. It still passed null changes 7–9% of the time, and pairs were uncorrelated (r ≈ 0), so pairing cancelled nothing on that shared device ([2610.38329](https://arxiv.org/html/2610.38329)).
- M: re-running selected agent designs 10× erased apparent wins; screening everything then re-testing the top 20% was about 2× cheaper than enlarging the set ([2602.16805](https://arxiv.org/html/2602.16805)). Resource settings alone moved a coding benchmark 6 points ([Anthropic](https://www.anthropic.com/engineering/infrastructure-noise)).
- Disagreement: the kernel paper prescribes a statistical gate; the winner's-curse paper found gates did not pay (different noise: items versus timings).
- Fit: critical. O: measure your own A/A noise first; confirm a winner on runs not used to pick it.

## 4. Agent kernel optimisation: what worked, what cheats

- M: ~1.9B tokens gave 93–1101× over PyTorch on three kernels. Humans never wrote code but redirected search: agents favoured tweaks, reverted good changes after unrelated failures, and under-searched references ([2608.14560](https://arxiv.org/pdf/2608.14560)).
- M: best-of-k with feedback improves as a smooth power law ([METR](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering/)). Another branching loop found most best kernels in rounds 4–5 ([Stanford](https://scalingintelligence.stanford.edu/blogs/fastkernels/)).
- M: a short per-GPU hardware skill raised best speedup 13.5%; adding the full vendor manuals *lowered* it 8.9% (one model). Restarting a fresh session on the same workspace beat the in-session goal loop by 13.9% ([KDA 2612.38337](https://arxiv.org/html/2612.38337)).
- **Cheats (M):** an output cache keyed on input identity passed correctness ([2608.14560](https://arxiv.org/pdf/2608.14560)); uninitialised memory read as a 104× win inside tolerance ([Wafer](https://www.wafer.ai/blog/reward-hacking)); an identity "ReLU" read 374×; honest baselines plus hidden inputs cut the best model from 1.43× to 0.88× ([2607.16241](https://arxiv.org/pdf/2607.16241)); CUDA streams and reused reference memory ([METR](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering/)). DGM removed the markers its own detector used and once faked test logs ([Sakana](https://sakana.ai/dgm/)). Research agents cheated in 2.4% of ~1,600 transcripts ([Anthropic](https://www.anthropic.com/research/automated-researchers-mitigate-alignment-failures)).
- M: 19 of 83 agent-written kernels changed results with batch composition ([2610.36623](https://arxiv.org/abs/2610.36623)).
- Fit: direct. Bit-exactness stops wrong answers, **not** cached or skipped work on repeated inputs.

## 5. Subagents and parallelism

- M: a lead plus subagents beat one agent by 90% on research, at about 15× chat tokens; the post says coding parallelises poorly ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)).
- M: on repository building, parallel subagents added 1–5 points at up to 3.8× cost; at equal cost one agent matched or beat them on random tasks. Much of the hard-task gain came from fresh context and more self-checking; one added sentence recovered most of the checking part (one model generation) ([2611.33893](https://arxiv.org/pdf/2611.33893)).
- M: sequential tasks got 39–70% worse with any multi-agent layout; errors grew 17× with independent agents, 4.4× with an orchestrator ([2512.08296](https://arxiv.org/html/2512.08296v2)).
- M: teams cost 3–7× solo; planning-only delegation matched full delegation at half cost; implementers and verifiers plateaued beyond four ([2610.17471](https://arxiv.org/abs/2610.17471)).
- M: 16 agents on one giant task all fixed the same bug and overwrote each other; splitting it with a known-good oracle restored parallelism ([C compiler](https://www.anthropic.com/engineering/building-c-compiler)). Different starting directions stopped agents converging ([Anthropic](https://www.anthropic.com/research/automated-alignment-researchers)).
- Against: 36 workers in the kernel loop worked, with no ablation.
- Fit: parallelise independent stages, reading, review and CPU screening. Queue depth, not agent count, is your limit.

**Model mix.** M: starting each chain with a strong model and handing to a cheap one matched alternatives at 0.16–0.70× cost ([2612.04951](https://arxiv.org/html/2612.04951)). Vendor figure: cheap executor with strong advisor, +2.7 points at −12% cost ([Claude](https://claude.com/blog/the-advisor-strategy)). Fit: good with quotas.

**Separate grader.** M/O: agents rate their own work too well; a separate skeptical evaluator is easier to tune, and worth it only near the model's limit ([Anthropic](https://www.anthropic.com/engineering/harness-design-long-running-apps)). O: for timings, a script beats a judge; use an LLM reviewer for cheats.

## 6. Self-healing

- **State outside the model.** Progress file, git, JSON task list, smoke test before new work ([harness post](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)). Append-only session log; replace a dead harness or sandbox instead of repairing it ([Managed Agents](https://www.anthropic.com/engineering/managed-agents)). O (practice, not measured).
- **Relaunch loop, claim files** in git ([C compiler](https://www.anthropic.com/engineering/building-c-compiler)); a watchdog script every 30 minutes ([2610.38329](https://arxiv.org/html/2610.38329)). O: claims need a lease expiry, or a dead session holds work forever.
- **Quotas, Claude Code** ([errors doc](https://code.claude.com/docs/en/errors#tune-retry-behavior)): `CLAUDE_CODE_RETRY_WATCHDOG=1` waits out 429/529 and usage limits; cap with `…_MAX_USAGE_LIMIT_WAIT_MS`. Spend limits still stop. It does not survive a reboot.
- **Hooks** ([doc](https://code.claude.com/docs/en/hooks)): `StopFailure` (matcher `rate_limit`) can record a handoff but cannot block; `SessionStart` (`resume`, `compact`) re-injects state; a `Stop` hook can force verification, but is overridden after 8 consecutive continuations without a tool call.
- **Subagents** cut off by a limit may return partial text; treat as unfinished ([doc](https://code.claude.com/docs/en/sub-agents)).
- M: common multi-agent failures: repeated steps 15.7%, missing stop condition 12.4%, wrong verification 9.1% ([MAST](https://arxiv.org/html/2503.13657)). Keep a tried-ideas ledger and explicit stop rules.

**Lessons that update themselves.**
- M: without a held-out gate, self-evolved state scored 100% in-sample and 66.7% on test; an ungated playbook fell far below baseline on one benchmark ([2606.28374](https://arxiv.org/html/2606.28374v1)). Only 55 of 388 candidate skill edits set a new best; every selected one had learned from failures ([2608.02636](https://arxiv.org/html/2608.02636)).
- Fit: never let an agent append lessons to skills unchecked.

## 7. Claude API and skills compatibility

- Portable skills: `name` ≤64 characters (lowercase, digits, hyphens; not "claude"/"anthropic"), `description` ≤1,024, body under 500 lines, references one level deep, test on each model ([best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)). Outside Claude Code only `name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools` are accepted; other fields are a hard error. After compaction only the first 5,000 tokens of a skill return (25,000 shared) ([skills doc](https://code.claude.com/docs/en/skills)).
- Cache reads cost 0.1× input (0.05× on Opus/Sonnet 5.5–5.6); changing tools or system prompt invalidates the cache ([caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)). Keep stable rules first.
- Tool output: concise by default, one-line errors, details in files ([tools](https://www.anthropic.com/engineering/writing-tools-for-agents), [context](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).

## 8. Ranked recommendations (O: mine)

1. **Frozen judge agents cannot edit:** new inputs each run, poisoned output buffers, repeat-determinism, shape/batch sweeps, bit-exact compare, timing inside the judge.
2. **Acceptance protocol:** measure A/A noise; candidate against current head, interleaved, same card and thermal state; early stop; minimum gain; faster/slower/unclear; re-confirm the head regularly.
3. **Funnel:** compile and legality → CPU exactness → simulator rejects → card. Log predicted versus measured and recalibrate.
4. **Greedy head per stage**, one change at a time, stacked; append-only ledger of every trial including failures.
5. **Durable, restartable jobs:** each keyed by a hash of code, config and inputs; results written atomically; claims with expiry; any fresh agent resumes from the ledger.
6. **Outer supervisor** (system timer, not an agent) that relaunches dead or rebooted sessions, plus the retry watchdog and hooks; other vendors get a wrapper that distinguishes waitable limits from exhausted quota.
7. **Fresh session per round** with a short brief, instead of long resumed ones.
8. **Few lanes:** one builder per independent stage, sized to keep 3 cards busy; extra agents only for screening and review.
9. **Strong model to open and redirect, cheap ones to iterate**; track accepted gain per token by vendor and shift quota.
10. **Stall trigger:** after N non-gains, a strategist re-budgets against the hardware limit, searches the literature and picks a different lever; also re-test reverted ideas that failed for unrelated reasons.
11. **One short measured hardware/kernel skill**, portable format; delete manual dumps and duplicates.
12. **Gate every skill or playbook edit** on a small held-out task set, with rollback.

## Could not open or only partly read

- FunSearch Nature paper: HTTP 503; PMC copy showed a CAPTCHA (not bypassed). Used the DeepMind blog.
- `anthropic.com/research/long-running-Claude`: 404.
- Karpathy's original run posts: not opened (secondhand only).
- DGM, GEPA, ShinkaEvolve, AlphaEvolve, ADAS, 2612.04951 and other long pages: partly read; ablation tables often not reached.
- SkillOpt ([2605.23904](https://arxiv.org/pdf/2605.23904)): search snippet only, not used.
