---
name: qwen4-swarm-120k
description: "[quote removed]"
metadata:
  node_type: memory
  type: project
  originSessionId: <uuid>
  modified: 2026-12-27T03:17:12.059Z
---

On 2026-12-25 the user reopened speed work on Qwen4 (closed since 2026-12-23, see [[qwen4-race]]) for one goal: 20 to 30 parallel sub-agents, at least 120K context each (128K also asked), 100 tok/s each. TP=3 only; one engine per card is on hold because its memory does not fit. Use the IronGate loop ([[irongate-loop-skill]]).

**Why:** a local, free worker swarm under one planner.
**How to apply:** work and results in `/srv/dev/projects/qwen4-race/swarm/TRIALS.md`. Measured start: 30 chats 28 tok/s each, about half the time lost to heat pauses.
User recalibrated the target on 2026-12-25: 14 to 18 ms per step and near-zero heat pauses, heat limits never raised. Approved for later: compressed KV cache (int8 keys, 4-bit values) on two cards with a quality check, 30 chats, 128K. State 15:40: new kernels all behind switches on branch `qwen4/swarm-attn`, live server unchanged; TRIALS.md section 16 has real speeds and the switch list.
User on 2026-12-25 evening: build as if heat were not an issue, so design for 1725 MHz and judge by speed without pauses; the heat guard itself was not released. User still wants 100 tok/s per session; told them 30 at once is out of reach, about 8 active ones is the estimate.

**State 2026-12-25 21:45:** compressed cache (VJ_Q4_CACHE_PACKED) passes quality at 120K. Cache split over two cards (VJ_Q4_KV_SPLIT) fits 30 chats x 118K for real: 31 ms step, about 32 tok/s per chat without heat pauses, about 15 with them; 4 chats 130, 6 chats 102. All off by default, live install untouched. The rare odd token is SOLVED (23:00): the packed exchange VJ_Q4_AR_PACKED shared its cells with the tagged one; fixed with own cells, proven with a control run. Not the machine, not the split; the live server never had it. hsa async copies of about 1 MB sometimes never end; the live source uses the same call without a time limit. Details in TRIALS.md sections 20 to 23.

Lanes attn, draft, moe, mix, xchg in `/srv/dev/projects/qwen4-race/lanes/` (`lane.sh LANE 3` starts, `checkin.sh` shows the state, COMMON.md, ACCESS.md, LEARNINGS.md, DEAD_ENDS.md). All card jobs of this session go through `lanes/bin/gpuq` (one at a time). Always start pi with `</dev/null`.
Measured before the lanes: 30 chats 32 tok/s each, 16: 49, 8 with drafts: 85, 4 with drafts: 132. The user refuses MFlashKV; lossy options need the 118K quality test first.

**State 2026-12-26 02:45 (MEASURED at 118K, all exact switches, answers identical):** 30 chats 26.0 ms per step = 37.5 tok/s per chat unpaused (17.5 with heat pauses), 16 chats 58.7, 8 with drafts 93, 4 with drafts 138. Goal 14.3 ms at 30 chats. Five Astra lanes climb endlessly (`lanes/climb.sh`, orders in `lanes/CLIMB.md`, facts in `lanes/LEARNINGS.md` and `DEAD_ENDS.md`), user wants check-ins every 10 minutes in at most three lines. Integration branch qwen4/swarm-attn; table run `swarm/table.sh`.
**Closed:** index stride and share, the user's sparse-attention formula (tested on real data, 11 to 18 % error). IronGate simulator repaired as version d6476e8ccf61.

**2026-12-26 11:05, table 7 at 118K (unpaused / with heat pauses, tok/s per chat):** 30 chats 48.3 / 20, 20 with one draft 64.0 (slowest 61.2) / 29, 16 chats 70.7 / 38-44, 16 with one draft 77.2 (slowest 71.4) / 38, 8 with one draft 109.5 / 64-75, 4 with three 154.8 / 102-112. The 21.8 GB word table must be in memory: disk reads cost 3 to 7 ms per step with new texts (the live server lacks this fix, ask the user first). Details: `lanes/LEARNINGS.md`.

**User decisions 2026-12-26 11:20:** two lanes only (mix = mixers + router, moe = dense products + experts), hourly check-ins, coarse block scan / StrideKV / IndexCache closed for good, DFlash2 on hold until the suffix test at 8 chats is in. **Wall clock, 60 s at 118K:** 1282 MHz beats 1725 everywhere (30 chats 31.9 against 21.7, 16: 54.0 / 34.9, 8 with one draft 87.4 / 58.6 tok/s per chat).

**HorizonKV (user request 2026-12-26 16:00):** only the saved sessions were taken over, exact: `swarm-attn/tools/q4/q4_park.hpp`, 118K chat saved in 0.5 s, back in 0.45 s, files in `/srv/ai/work/qwen4-park` (contain chat texts). Off by default, not in the live server: ask the user first. Its NVMe paging and 16-step reuse were left out (slower for the swarm, 91 to 93 % same top word).

**ONLY the abliterated weights (user order 2026-12-26):** `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit`, for the live server (`current` -> `ccb80696-ablit`), all swarm tests and lanes. Word table lies in `/srv/dev/ai-models/qwen/...-ablit/`. Original weights deleted 2026-12-26 with the user's yes.

**ENDED by the user 2026-12-26 22:45** ("[quote removed]"): no lanes, timers or card jobs left. Do not resume unasked. Start with `/srv/dev/projects/qwen4-race/HANDOFF.md`. Goal of 100 tok/s for 20 to 30 chats not reached (48 at 30, 72 at 16, without heat pauses). Open offers: swarm kernels and saved chats into the live server.

**SPRINT 2026-12-26 22:47 to 2026-12-27 02:00 (user order), FINISHED.** Exact version 30 chats 48 -> 51.7 tok/s each, switched turbo 54.9; the goals 70 / 80 / 105 were not reached. Table and start command: `/srv/dev/projects/qwen4-race/HANDOFF.md`.
**LIVE since 2026-12-27 04:15 (user order):** swarm engine and parked chats are in `vegajet-qwen4` (30 chats of 122,880, turbo off), `current` -> `8b0dc9d6-swarm-ablit`, rollback `ccb80696-ablit`. Source branch `qwen4/live-swarm`, not pushed or merged. This replaces "open offer" and "[quote removed]" above.

**User rule for lossy speed (2026-12-27):** no "lobotomized" model for scoreboard numbers. A lossy switch may cost at most 0.3 points of next-token accuracy AND must not degrade free-form coding or reasoning, otherwise drop it. **Why:** leaving out expert layers reached 73 tok/s and passed the facts and code checks, but wrecked fresh text (66 -> 53 %). **How to apply:** `STRICT=1 swarm/gate3.sh`, always with text that is not in the context.
