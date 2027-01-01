# What made agent-driven speed work fast or slow (recorded data, snapshot 2026-12-26 01:07)

Paths are under /srv/dev/projects unless absolute. DS = ds41-iq1m (DeepSeek), HY = hy41-flash.
Labels: **counted** = from a ledger; **classified** = by me with a regex on log lines (not hand-checked); **derived** = computed, with the stated error.

## 1. Card runs by outcome (classified; DS/CARD-LOG.tsv and HY/CARD-LOG.tsv plus the run logs)

| outcome | DS (877, 24 Dec 15:03 to 26 Dec 00:58) | HY (263, 24 Dec 21:58 to 26 Dec 00:55) |
|---|---|---|
| ok (rc=0) | 499 (57 %) | 165 (63 %) |
| wrong result / exactness failed | 127 | 13 |
| never ran: cancelled or queue timeout | 48 | 14 |
| never ran: card VRAM not drained | 22 | 2 |
| never ran: safety latch HOLD | 16 | 7 |
| never ran: card guard (hung card) | 14 | 7 |
| never ran: queue closed, missing --desc | 14 | 1 |
| setup: missing file, unlisted or over-limit kernel, bad env | 36 | 13 |
| setup: engine refused launch, upload, alloc | 18 | 10 |
| setup: card memory busy, wrong card-selection env | 15 | 3 |
| heat stop | 11 | 11 |
| time limit / hang / fault / crash | 14 | 4 |
| cause not in the log, or log gone | 43 | 13 |

- "Never ran" plus "setup": 183 of 877 (21 %) DS, 57 of 263 (22 %) HY. These produced no result for card-independent reasons.
- Kernel-gate and checksum-manifest FATALs are CPU-checkable: 15 + 8 in DS, 6 + 4 in HY.
- "VRAM not drained": all 24 cases fall on 24 Dec, none after 23:45. Both card.sh scripts retry this case.
- HOLD runs span 24 Dec 20:22 to 25 Dec 09:55. Lanes kept submitting into the closed queue (HY lane draft: 7 in a row).

## 2. Repeated mistakes (derived from the same logs)

- A failure with the same signature as that lane's previous failure: DS 62 of 364 (17 %), HY 10 of 99.
- Longest streaks: astra "verify-sweep parity failed" 9 in a row, main the same 8, astra "VerifyTx step/rollback" 6, main HOLD 6. Lane attn failed "evicted=FAIL" 9 times.
- Same env mistake (VJ_GPU_DEVICES, only one card visible) across lanes csa, attn, experts, xdown, dshead: 7+ runs.
- Gate refusals (cheap, no card time): DS 121 against 342 passes. Top: "3 runs in the last hour" 34, failed run not explained 16, no proof 15 (DS/GATE-REFUSALS.tsv, GATE-PASSES.tsv).
- Simulator fed made-up addresses: 240 us claimed, 63 us with the real list, 88 to 102 measured (memory/irongate-simulator.md, HY/RAW-RACE.md).

## 3. Card time and queue

| | DS | HY |
|---|---|---|
| card seconds, total | not recorded; rough 41,500 over 473 runs | 14,500 recorded |
| of which failed runs | rough 31 % | 3,551 (24 %) |
| heat stops | rough 1,560 | 1,454 |
| queue wait, median / p90 | 7.7 / 43 min | 3.1 / 15 min |
| queue wait, sum over jobs | 287 job-hours | 26 job-hours |
| cancelled jobs, their waiting | 48, 19 job-hours (median 22 min) | 14, 3.3 job-hours |

DS seconds are derived (log birth to last write, minus the last "remaining_sec" wait line; +-15 s each, 46 % of runs not timeable). HY has a sec= column. Waits overlap, so job-hours are not wall time.

**Card cost per gain.** HY raw-decode race, 25 Dec 19:35 to 26 Dec 00:56: 26 runs (19 ok), 3,617 card-seconds, 7.55 to 6.86 ms (131 to 145.8 tok/s), about 520 card-seconds per 100 us, 2.8 tok/s per wall hour (HY/CARD-LOG.tsv, RAW-RACE.md). HY whole period: roughly 650 card-seconds per recorded positive measurement (14,500 s / about 22 distinct positive LEARN/RESULT rows). DS: about 19 card runs per recorded positive LEARN (877 / 46).

## 4. Forecast against measured (DS/LEARNED.tsv, HY/LEARNED.tsv)

| | DS | HY |
|---|---|---|
| rows with both numbers | 69 | 30 |
| positive gain / no credit / slower | 46 / 13 / 10 | 27 / 0 / 3 |
| median measured/forecast, gains only | 0.91 | 0.91 |
| gains reaching at least 80 % of forecast | 29 of 46 | 15 of 27 |
| sum measured / sum forecast | 74 % | 81 % |

HY rows include about 3 repeats and 2 rows that are costs, not gains. DS also has 69 DROP and HY 36 DROP rows (ideas killed before any credit).

**By kind of change** (I tagged the rows by hand; "hit" = at least half the forecast):

| kind | n | hit | under half | zero or slower | median m/f | median gain of hits, us |
|---|---|---|---|---|---|---|
| kernel rewrite (registers, rows per lane, layout) | 27 | 22 (81 %) | 2 | 3 | 0.92 | 910 |
| host, disk, placement, BAR0 | 14 | 8 (57 %) | 2 | 4 | 0.89 | 1134 |
| fewer memory trips, prefetch, start earlier | 14 | 7 (50 %) | 5 | 2 | 0.52 | 365 |
| fusing or joining launches | 16 | 6 (38 %) | 5 | 5 | 0.21 | 611 |
| second AQL queue, cross-card exchange | 7 | 4 | 0 | 3 | 0.52 | 862 |
| 8-bit precision | 2 | 2 | 0 | 0 | 1.45 | 2474 |

- Joins that poll inside a launch lost on the cards three times although the simulator promised gains (memory/hy41-agent-orders.md). HY join64: forecast -254 us, measured +1.55 ms. @next: 37 launches fewer, 259 us slower (RAW-RACE.md). DS/DEAD_ENDS.md: fusing was faster in 3 of 14 cases.
- "Fewer launches" credit per boundary was wrong: 2.56 us assumed, 0.5 measured (@last), negative for @next.

**Simulator.** DS/clmega/work/sim-misses.tsv (17 rows, 8 kernels, a list of misses): simulator faster than card by 14 % on average (7 to 30 %). The documented accuracy is 4.7 % mean on held-out and 10.8 % on a blind set, "nearly always too fast" (memory/irongate-simulator.md). It does not charge for waits/polls or cold code, and is too optimistic for scalar-load streams (120 against 175 us, DS/DEAD_ENDS.md).

## 5. Lanes dying, and what restarted them

| event | data | source |
|---|---|---|
| HY lane rounds that hit a rate limit | 121 of 287 round lines: balance 33, prefill 31 (Neon), core 16, draft 14, q8 11 (OpenCode), synth/ffn/attn 4 each (Codex). Each sleeps 600 s: about 20 lane-hours (derived) | HY/*/work/rounds.log |
| DS rounds | 282: 207 rc=0, 52 rc=1, 22 rc=3 (agy quota 429), 19 under 60 s | DS/*/work/rounds.log |
| Neon quota out | 24 Dec 21:09 to 22:17; 25 Dec 22:28 until 30 Dec 23:20 | DS/OVERNIGHT_REPORT.md, memory/neon-two-at-most.md |
| Claude usage limit | 25 Dec 14:52 to 18:00 no Opus workers; 17:48 pause, 18:50 restart | DS/HANDOFF.md, HY/RACE.md |
| all agents stood still (session restart) | 25 Dec 11:10 to 11:41, no card run lost | OVERNIGHT_REPORT.md |
| reboot / PC restart | 24 Dec 20:23 to 20:38; 25 Dec about 09:52 to 10:20 | same |
| login failures | no usable count; 4 round logs match 401/login patterns, unchecked | round logs |

Restart mechanisms seen:
- **Worked:** DS main/work/overnight/loop.sh (no model calls, every 30 min; restarts lanes, reads "Resets in"; its report shows 14 restarted, 10 waits-for-quota, 3 unblocked, 2 hold recoveries). pi-lane.sh writes a quota-until file and lets DeepSeek stand in for Neon with a handover. qwen4 climb.sh waits 20 min on a limit; reaper.sh closes pi processes stuck after their final answer.
- **Gaps:** HY ds-lane.sh and astra-lane.sh `exit 1` after three short rounds and the scripts have no restart (service settings not checked). neon-lane.sh polls every 10 min instead of sleeping to the reset time. qwen4 lane.sh just stops on a limit. Claude subagents were resumed by hand (SendMessage).

## 6. Coordination waste

- Stale or cancelled jobs: see section 3.
- Order that helped: one deciding combined run first, one waiting job per lane (both card.sh).
- Duplicate work: gate refused 3 re-measurements of an already measured proof; lane plain2 reproduced plain's L2-preload finding (HY/LEARNED.tsv); HY logs some runs twice under two ideas. No record allows a full duplicate count.
- Merge conflicts: not recorded. Commit messages mentioning "conflict" since 22 Dec: DS 29, HY 19, qwen4 12; this is not a conflict count.
- Audit of 24 Dec (memory/agent-workflow-lessons.md): 201 of 515 card runs failed, 126 KB shared brief, no merge for over two hours. Today DS/COMMON.md is 83 KB, HY/COMMON.md 37 KB, against the 25 KB advice.

## 7. Speed over time

| engine | measured path | source |
|---|---|---|
| DS one row | 26.1 ms (23 Dec) → 19.7 (24 Dec 17:50) → 15.0 (19:05) → 11.07 (25 Dec 00:56) → 11.07-11.11 (25 Dec day) → 11.46-11.59 (26 Dec 01:03, cause open) | memory/ds41-iq1m-engine.md, DS/HANDOFF.md, OVERNIGHT_REPORT.md |
| DS six rows at 1M | 59.93 → 38.78 ms (25 Dec) | DS/HANDOFF.md |
| DS prefill, exact | 361.7 (24 Dec 23:18) → 439.6 tok/s (25 Dec 04:46); 8-bit 949, failed quality | OVERNIGHT_REPORT.md, HANDOFF.md |
| HY raw | 131 (25 Dec 19:35) → 145.8 (26 Dec 00:33) | HY/RAW-RACE.md |
| HY with drafts, en / code | 130.9 en (25 Dec 14:40) → 176.7 / 207.1 (26 Dec 00:14) | same, HY/RACE.md |
| Nano, one day | raw 207 → 214; MTP 258 → 271.5 | memory/m5n-port.md |
| Qwen4 | 212 raw, 23 Dec, "stuck"; new lanes since 26 Dec 00:45, no measured climb result yet | memory/qwen4-race.md, qwen4-race/lanes |

The large raw gains came early (DS 15.0 → 11.07 in 6 h on the first full night), then flattened.

**Per lane type.** Speed per day per engine cannot be derived: lanes changed engines (Neon lanes ran DeepSeek stand-ins) and combined runs are logged under the coordinator. One weak signal (DS): Claude-lead lanes `cl*` had 217 card runs, 53 % ok, 25 positive measured LEARN rows (8.7 runs each); other lanes (Neon, DeepSeek, Astra mixed) 538 runs, 56 % ok, 21 rows (26 runs each). Confounds: later start, better tools, different logging discipline.

**CPU hill climbing (live, unverified on cards).** HY astra2: 28 variants in 12 min, 6 kept, simulated 2567.8 → 2549.7 us (-0.7 %). astra3: 67 variants in 15 min, 8 kept, 12294 → 12240 us (-0.4 %) (LANE/work/CLIMB.tsv). Parameter tweaks yield under 1 %, below the simulator's error.

## 8. What the data does not support
Card seconds for DS; cost per adopted (not just measured) gain; engine-type productivity; merge-conflict and duplicate-idea counts; login-failure counts; any qwen4 or Nano card-run statistics (no CARD-LOG).

## 9. Actions (ranked)
1. CPU preflight before queueing: the full load path (kernel gate, manifest, files, env, VRAM need, --desc) in dry mode.
2. Block a run whose lane's last failure has the same signature unless a CPU reproduction passes; an EXPLAINED line alone is not enough.
3. Check queue mode (HOLD, card guard) once, and park the job until open, instead of logging a failed run.
4. Forecast haircut by kind; no card run for a launch join without real-address simulation and a wait model.
5. Prefer kernel rewrites and host/disk work; treat fusing as low probability.
6. One supervisor loop for all lanes: parse the reset time, sleep until it, fail over, restart short-round exits, never poll.
7. Record sec=, wait, failure class and lane engine in every CARD-LOG row; without that the next study has the same holes.
8. Cancel or merge waiting jobs on every base change.
9. CPU climbs: require a minimum step (for example 1 % or a different structure) before handing to the cards.
10. Keep COMMON.md under 25 KB, append-only history elsewhere.
