# VegaJet bottlenecks and plan, 28 December 2026, version 3

Assumes the new fan solves cooling. Replaces version 1 (`PLAN-round1.md`), which keeps the full fan and backup details.
Six more read-only DeepSeek agents looked for software fixes (`round2/reports/`). Their main proposals were checked against source, logs and the simulator.
No card runs were started and no engine was changed.
**MEASURED** = on the cards. **SIMULATED** = CPU simulator. **DERIVED** = arithmetic. **REPORTED** = agent finding, not rechecked.

## The answer in short
1. The pasted list names mostly the right problem areas, but many of its numbers are old and several claims are wrong.
2. With cooling solved there is no single big switch left. Known software work is worth a few percent per engine.
3. The largest open question is Hy4.1's search at very long context: it takes about twice as long on the cards as the simulator predicts.
4. A tested backup exists since tonight. Space is no longer critical: build disk 82 % full, system disk 86 %.
5. Drafts pay in most cases, the cards are not badly balanced, and the simulator is good for single kernels but not for whole steps. See section 8.

## 1. Is the pasted list true?

| Claim | Verdict | What the records show |
|---|---|---|
| Memory speed limits everything | Partly | True for reading weights. Many kernels are far from that limit: Nano's dense part reaches about a third of it (REPORTED) |
| Memory clock may be stuck at 1,000 MHz | **False** | 1,140 MHz in every sample above 100 W, all cards, 23 to 28 Dec |
| Card 1 has only an x8 slot | True | Both x16 slots already hold MI50s, so swapping slots cannot fix it |
| Hy4.1 has 7.5 to 8.5 GiB free per card | **False now** | About 1.9 GB free at peak |
| Nano has 8 to 10 GiB free | **False** with ten 250K chats | About 3.6 GiB free |
| Hy4.1 four-token pass 14.23 ms | Outdated | 11.9 to 12.2 ms on short text |
| Hy4.1 long search is the top loss at 1M | True | 2.02 of 11.74 ms for one token; about 7.9 of 26.7 ms for four (older build) |
| Hy4.1 drafter is right 40 % when it says 70 to 80 % | Not shown | No stored table found. The 0.80 limit already won a sweep on the cards |
| Nano's dense matrices are its top loss | True | 6.8 of 16.0 ms in the newest build |
| Nano loses 15.2 % from 64 to 256 tokens | About right | 14.4 % with 10 chats, 13.0 % with 8 |
| Nano has a saved-chat bug | Outdated | A repair is recorded |
| Qwen4 stream mixing is far above its floor | True | 2.90 ms with 30 chats. 0.21 ms counts only weight reads; REPORTED realistic floor about 0.7 ms |
| DeepSeek gets 1.27 tokens a step from drafts | One case only | Another text gave 2.02 |
| DeepSeek spills 69 of 384 experts a layer | Not supported | About 3.7 experts per word come from RAM |
| Build cache is overflowing | **False now** | 0.3 of 40 GB used |
| 40 % of runs fail | True as a count | 582 of 1,444. In Hy4.1's log, failed tests used 27 % of test time, about 2 hours |
| Model loading costs over 2 minutes a run | Outdated for Hy4.1 | 30 to 34 s in all recent logs that show it |
| The simulator's accuracy check is broken | Partly | One fitting script (`calib.py`) is broken. The second check works: 7.3 % mean error, worst 69 %, over the smaller saved kernel cases |
| No backup, nearly full disks | Was true | Backup made and tested tonight on the INTENSO drive. 29 GB free on the system disk after the clean-up, 5.9 GB on the build disk |

## 2. The real bottlenecks, cooling solved

| Engine | Where the time goes | Can software fix it? |
|---|---|---|
| Hy4.1 at 1M | Search of the context: 17 % of a plain token, about 22 % of a drafted follow-up answer (DERIVED). Drafts bring almost nothing there: 96.3 against 96.1 tok/s | Partly. Best open question |
| Nano, 10 chats | Dense matrices 6.8, experts 5.1, card exchange and latent stage 2.3, index 0.8 of 16.0 ms | Partly. Index already fell from 2.1 to 0.8 ms |
| Qwen4, 30 chats | Experts 4.8, linear attention 3.8, mixing 2.9, exchange 2.7 of 19.4 ms, spread over about 820 launches a card | A few percent |
| DeepSeek | RAM waits about 1 of 12 ms; no single part worth 1 ms | Parked by the owner |

**Software cannot fix:** the x8 slot, 32 GB per card, memory speed, the missing matrix units of this chip.

## 3. Software fixes worth doing

### Step 0: protect the work (done)
- **Done:** IronGate, queue page and tools, shared skills with the MRI export, and the notes and scripts of Hy4.1, Qwen4 and DeepSeek are in local Git. Nothing was pushed.
- **Done:** backup and test restore. From now on one command does both: `/srv/dev/projects/vegajet-ops/backup.sh`.
- **Done, with the owner's yes:** deleted `ds-v4.1-flash-dfly2-b6` and six saved Qwen4 chats in `qwen4-park`; free space on `/` went from 14 to 29 GB. Qwen4 now keeps at most 8 GB of saved chats.
- **Taken off the deletion list:** `deepseek-v4.1-flash-1214-gsq-rco-iq1m` and `ds41-1214-dspark-q3` (DeepSeek's draft model; the owner's note says it stays) and `m5n-scratch` (Nano's test scripts use it).

### Step 1: check what is installed
- **Done on 28 December, 22:20:** the installed Qwen4 and Hy4.1 servers pass their own live tests on the cards (chat, second turn, tool call, streaming; Qwen4 also a 31,000-token prompt and its cache). Repeat with `vegajet-ops/live.sh qwen4|hy41`. Not a word-for-word comparison with a reference run.
- Find out why Hy4.1 gave different internal values for the same prompt (test build; all words matched).
- After the fan: run the before/after test in `PLAN-round1.md`, phase 1.3. Without heat pauses Qwen4 measured 50.4 instead of 32.5 tok/s per chat with 30 chats.

### Step 2: Hy4.1 long-context search
**2a. One diagnostic run at 1M.** The search takes about 168 us a layer on the cards (MEASURED, with timing marks). The simulator says 80 to 88 us with a realistic share of blocks left open.
- Record the kernel's own phase times and its count of blocks the quick filter leaves open. The kernel already writes both.
- If the whole gap could be removed: about 10 % on drafted follow-up answers at 1M (DERIVED upper limit).
- **Stop** if the gap turns out to be waiting between cards or timing marks.

**2b. Three exact improvements, tested together:**

| Change | State | Expected at 1M |
|---|---|---|
| One shared filter pass for all draft tokens | built, CPU-exact, never run on cards | about 1 % (SIMULATED) |
| Faster lookup for copied text | built, CPU-exact, never run on cards | about 1.3 % (DERIVED) |
| Tighter filter: blocks left open fall from about 45 to 11 % | idea and CPU study only | about 1.3 % (DERIVED) |

- The tighter filter was rejected because it saves only about 120 us on a single token. With four draft tokens the search runs four times, so it may save about 480 us and is worth a new forecast.
- **Expected together: 3 to 4 %. Stop** below 2 % in two alternating pairs.
- Owner's yes needed: Hy4.1 speed work is closed.

### Step 3: Nano (the other session owns it)
- **Done tonight:** the exact faster version is now the default of `nano-swarm`, about 90 tok/s per chat with ten 250K chats, up from 84.2 in the comparison run. Its commit also adds a separate `nano-swarm-turbo` for the 8-bit exchange: about 94, but its output differs.
- **Next:** dense matrices in one launch with twice as many threads per group. The existing one-launch kernel is **not** faster: 57.6 against about 45 us and 99.5 against about 98 us on two shapes (profiled, two repeats).
- Test three shapes on one card first. **Stop** if they save less than 0.8 ms a step together. The agent's +12 % is not credible before that test.
- Drafts from repeated text are off by default. Try once on real editing chats; keep at +5 %.

### Step 4: Qwen4, one combined run

| Change | State | Expected with 30 chats |
|---|---|---|
| Smaller mixing groups (`low32`) | patch ready, CPU-exact, never run on cards | 0.15 to 0.3 ms |
| Router reads its matrix once instead of twice (`VJ_Q4_MIX_FOUR=32`) | switch exists; the same tile size lost on large matrices | 0 to 0.24 ms |
| Move the end of the first mixing half into the second | idea | 0 to 0.15 ms |

- **Expected together: 1 to 3 %. Keep** only at 0.35 ms or more, with identical output.
- **Done on 28 December, 22:00. Not adopted.** MEASURED, 30 chats, every variant twice: 20.36 ms today, 20.34 with the smaller groups, 20.31 with the other router size, 20.21 with both. That is 0.15 ms or 0.7 %, less than the 0.36 ms between two runs of the same variant. Output identical in 29,760 compared tokens. The third idea was not built: at most 0.15 ms expected.

### Step 5: less waste for every engine
1. **Done:** full accuracy run, 7.38 % mean error on kernels, bias -2.2 %, worst 69 %. Qwen4's mixer is now a permanent case (19.3 us MEASURED, 13.9 forecast). `join64` cannot be one: its error comes from launches waiting for each other, and the check looks at single launches. Hy4.1's search is left out with step 2.
2. **Done:** Hy4.1's `card.sh` now loads fast by default. Syntax tested, not yet used in a card run.
3. **Done with `vj check` (section 9).** Check module lists and file hashes before a run enters the queue. REPORTED: about a quarter of explained failures could be caught without cards. A stricter file-list check must accept both list formats in use.
4. **Done (section 9).** Stop retrying when the queue is on hold.
5. **Done:** all 125 repair proposals sorted, see `PROPOSALS-SORTED.md`.

### Step 6: shared software for all models
- Build on `vegajet-universal`: shared card exchange, one memory planner, automatic choice of kernel shape. Steps and stop tests are in `PLAN-round1.md`, phase 5.
- This saves work on each new model. It will not make the tuned engines faster by itself.
- **State on 28 December, 22:45.** Local branch `shared/engines-base` of `vegajet-universal`, folder `/srv/dev-bulk/builds/vj-shared/src`, overview in its `docs/SHARED_PARTS.md`. No engine was changed, nothing pushed.

| Step of round 1 | State |
|---|---|
| 1. Card exchange | **Done in the branch.** Hy4.1's version contains DeepSeek's. Qwen4 and Nano do not use this file but a second run path; its two copies are merged as well |
| 2. Heat pause | **Done in the branch.** The installed Qwen4 and Hy4.1 already read one common limits file (88 / 71). The hidden sensor of card 48 is missing: only the root guard is known to read it |
| 3. Memory planner | **Changed.** The engines' own formulas already match (0.1 to 1.7 %, Qwen4 2.6 to 4.4 % without what the driver takes; REPORTED, `vj-shared/reports/memory.md`). So the shared part is one list with a fit check, not a second set of formulas |
| 4. Automatic kernel shapes | **Done as a shortlist: `vj shapes`.** Replayed on 21 groups of stored card measurements, its pick was within 3 % of the best in 19 (median loss 0.6 %, worst 6.9 %; a random pick loses 9.2 %). Differences above 10 % are ordered right in 96 % of pairs, below 3 % only in 65 %. Weaker against repeated card runs of Hy4.1's expert kernels: 4 of 8 within 3 %. Some simulator constants were fitted on part of these cases. So the cards still decide between close shapes (`vj-shared/reports/shapes.md`) |
| 5. Qwen4 on `vegajet-universal` | **Stopped by its own rule.** It needs 90 % of the tuned speed; MEASURED earlier 99.6 to 104.1 against 212 tok/s, about half |

- **CPU tests repaired:** 44 of 647 failed on the unchanged base, now 1 of 650 always fails (the command reference is behind the code) and 1 now and then on a busy PC (`test_fast_cold_loader` expects two threads to overlap). 33 are skipped, mostly for missing model data. Details: `vj-shared/reports/base-failures.md`.
- **Three real bugs found that way,** all in the universal engine, none in the installed Qwen4 or Hy4.1: drafters lost batched checking (two causes), and a plan could contain an operation its kernel does not know. **Open:** the second batching fix changes behaviour and needs a card check before the universal engine is used.
- **Qwen4 runs on the shared parts (test version, 23:15).** Branch `qwen4/shared`, folder `/srv/dev/projects/qwen4-race/shared`. All 18 kernels are byte-identical to the installed ones. MEASURED, whole model, order old new new old:

| | Installed code | Shared code |
|---|---|---|
| Step, 30 chats | 20.58 ms | 20.61 ms |
| Step, 16 chats | 13.98 ms | 13.91 ms |
| Words | reference | identical, 33,000 compared tokens |

- New in it: before the chats get their memory, the server prints what they need and refuses sizes that do not fit, with the number of chats that would. Tested on the cards: "30 chats of 122880 tokens do not fit, at most 16 do". The forecast was 0.1 to 0.2 GiB off; half a GiB is kept free.
- Its full live test passes. After that test only the reserve was raised from 0.25 to 0.5 GiB.
- **Installed on 29 December with the owner's yes,** as `4fb9f5e5-swarm-ablit`; its live test passed on the cards before the switch. It is not faster; the gain is the memory check and one code base. The old version stays beside it.
- **Next:** Nano on the shared parts, in the Nano session. Hy4.1 already runs the same runtime file; DeepSeek is parked.

## 4. Agent proposals rejected after checking

| Proposal | Why not |
|---|---|
| Hy4.1: use the short-context direct search at 1M (+13 %) | SIMULATED at 980K: wrong output, and 1,035 against 64 us a layer. It would need a new kernel |
| Hy4.1: the filter leaves every block open | An earlier CPU study estimates about 45 % at 1M |
| Hy4.1: change draft depth because confidence is 7 times too high | It compared one example with the average of 30. Changing the limit already lost |
| All engines: poll the exchange flags in parallel (+2 %) | The flags are in the card's own memory, not across PCIe |
| Qwen4: split attention heads differently on card 1 | Already slower on the cards: 19.7 to 20.1 against 19.4 to 19.5 ms |
| Qwen4: new three-card exchange | Changes output, and only a rough estimate supports it |
| DeepSeek: larger exchange batches | Engine is parked, and the agent could not confirm the basis |

## 5. Realistic outcome

| Engine | From software | From the fan |
|---|---|---|
| Hy4.1 at 1M | 3 to 4 %, up to about 10 % more if the search gap can be removed | faster long reading; amount not measured |
| Nano | +7 % exact, already done tonight; the next step is unproven | none seen at 175 W |
| Qwen4, 30 chats | 1 to 3 % | up to +55 % |

## 6. Decisions
- **Decided by the owner on 28 December:** heat limits stay at 88 / 71 °C. Tools and notes go into Git. Hy4.1's search may be investigated. Shared infrastructure (step 6) is wanted.

### State of the plan, 29 December

| Step | State |
|---|---|
| 0, 4, 5 | Done |
| 1. Installed engines | Done, except the heat test, which waits for the new fan |
| 2. Hy4.1 search, and its differing internal values | Left out on the owner's order |
| 3. Nano dense matrices | Belongs to the Nano session |
| 6. Shared code | Done; the live Qwen4 uses it. Nano is next, in its own session |

## 7. Not checked
Card speed of the proposals above except Qwen4's combined run, the shared direct driver path on the cards from this branch, and why the system disk lost 7 GB during the first audit. Qwen4's saved chats are not the cause; they date from 27 December.

## 8. Three questions of 28 December, evening

### Are the drafts useless?
No. They pay with few chats and at normal context lengths, and stop paying with many chats or at 1M.

| Case | Without drafts | With drafts | Gain |
|---|---|---|---|
| Qwen4, 1 chat, 3 drafts | 163.5 | 301.7 | +85 % |
| Qwen4, 16 chats, 1 draft | 73.6 | 82.1 | +12 % |
| Qwen4, 30 chats, 1 draft | 51.7 | 52.6 | +2 % |
| Hy4.1, 8K | 114.7 | 162.7 | +42 % |
| Hy4.1, 64K | 98.4 | 142.8 | +45 % |
| Hy4.1, 980K, follow-up answer | 96.1 | 96.3 | 0 % |

tok/s per chat, MEASURED, not all from the same run.
- Nano's draft accuracy really drops: 1.00 accepted drafts a round in the first 64 tokens, 0.53 after that, while the experts touched per layer nearly double (41 to 77).
- Changing the confidence limit or the draft window did not help on Hy4.1 or Nano. A better draft model needs training. DeepSeek's training test was stopped by the owner.
- **Worth doing:** make checking several tokens cheaper (step 2) and copy repeated text (steps 2 and 3).

### Is the work split for x16 / x8 / x16?
Confirmed: card 45 runs at x8, the others at x16. The engines handle it differently:

| Engine | Split | Aware of the x8 slot? |
|---|---|---|
| Qwen4 | cards 0 and 2 hold the chat memory; card 1 has about 20 GB free and waits about 1.3 of 19.4 ms with 30 chats | Yes. Exchange changes for the slow link saved 0.8 ms, then more |
| Hy4.1 | nearly even, 22 / 21 / 21 heads | Exchange yes. The split gives the smaller share to card 2, but the x8 card is card 1: a wrong comment in `hy41_layout.hpp:49`. Transfer time over the slow link is about 0.5 % of a step (REPORTED) |
| Nano | even thirds | No, but its three cards spend nearly the same time exchanging (3.05 / 3.15 / 3.05 ms) |
| DeepSeek | not rechecked | - |

- Moving weights does not shrink what every card must send, so a new split cannot remove the x8 cost.
- Best remaining idea: split one Qwen4 expert block by rows, 0.5 to 0.9 ms or 3 to 5 % with 30 chats (ESTIMATE, not built). Three other ways to use card 1's idle time already failed.

### How wrong is IronGate?
- **Single kernels: good.** 7.3 % mean error over the smaller saved cases, 1.5 to 20 % by kernel type.
- **Hy4.1 changes: better than claimed.** 84 of 87 ledger entries with a positive forecast also measured faster; the typical result matched the forecast, but only 46 landed within 30 %. The ledger repeats some changes and mixes simulator forecasts with estimates.
- **Bad at:** kernels that wait for each other (`join64`: +254 us forecast, -1,564 us measured) and very long context (search about half the real time).
- The claim "six fusions: +681 forecast, -1,906 measured" was not found. One change, `join64`, makes up most of that number.
- **Rule:** trust it for yes or no on a single kernel. For waiting kernels, fusions and 1M context, one card run decides before more work goes in.

## 9. Shared workflow (built on 28 December, evening)
- One command, `vj`, for all four engines: status, next step, checks, card run, causes of failures, simulator accuracy, Git and backup. Source: `/srv/dev/projects/vegajet-ops`.
- The same checks now run before every card job of Hy4.1, DeepSeek and Qwen4's `ab.sh`: program, scripts, model files, kernel lists in both formats, address slide, free memory, queue open. A switch name that the program does not know is reported.
- A closed queue ends with code 75 after at most 3 minutes and counts as no failure. DeepSeek no longer sends up to 20 runs into a closed queue.
- Fixed from the healer's proposals: rounding in DeepSeek's `loop.py`, the message error in `news.sh`. Most of the others concern files of single lanes. The ones about the queue's test scripts under `~/local-ai/staged` belong to the session working there.
- Tested with a stand-in queue and against the installed Hy4.1 and Qwen4 files. `vj check qwen4` has been used before a real card run; `vj run` itself has not.
- `vj accuracy` refuses while a model is on the cards, because the simulator pauses then. Its first full run is done (step 5).
- Not merged: the engines' own proof gates (their limits differ on purpose) and the shared runtime code (step 6).
