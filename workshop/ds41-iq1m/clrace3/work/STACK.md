# 188 expert slots + p8 matrices as default: what is in the way (26 Dec, clrace3)
Code: merge-dec2 ed3ee580. CPU only, no card run, nothing committed. Scripts and logs: clrace3/work/stack/. I wrote the slots myself; clctx audits this.
MEASURED = card log. CPU = test or dry run of mine. READ, DERIVED, SIMULATED, ESTIMATE as usual.
Update 26 Dec: points A1 to A4 are built in iq1m/merge-stack1 (94e42954; 1ac847c0 = the same plus one line in --chat). R2 PASS (ms1_r2, 94e42954). R1 FAIL only on the missing line SPEC MATRICES (ms1_r1); again with stack1g (1ac847c0): PASS, all seven rules, 120 120 120 (ms1_r1b).
**OPEN (ms1_r1b):** chat 3 answer 1 parts from chat 1 answer 1 at word 159 (103764 against 11550) although message 1 is bit-equal. Near tie (0.15, one word at a time) or not: not measured. Rule and way: NOTES.md (399a9184; rides in clctx's second chat-save job or in r1.sh).

## Answer
- **--spec with the draft model: no blocker in memory or bits.** Missing are the default itself, a memory check in ordinary runs, and a run with the defaults and nothing named.
- **--chat: not ready.** It cannot hold 188 slots beside its tile buffers, its real memory use was never read, p8 never ran in it, and it cannot start behind 16,384 words. Three small repairs and one card run settle most of that.
- **p1m and p256k are "a real tail on a built state", not a text read to 1M or 256K.** p1m = a real 20K text repeated, with a real 12K tail turned to the new position (tools/iq_far_state.hpp:2-5: "FOR SPEED ... not for quality of text at that length"). Nobody has read a real text of 1M words with this engine.

## Blockers
### 1. Memory
| what | value | source |
|---|---|---|
| big block with 188 slots and the draft model | 33,216,790,528 B on each card | MEASURED, comb*, slotstwo1* |
| least left under 31.5 GiB, 8 loads at 12K / 256K / 1M | 476 to 485 MB, card 0 | MEASURED, "SPEC-MEMORY lowest" |
| beside the block | 103 to 130 MB | MEASURED, same logs |
| reserve that auto keeps | 209.7 MB, instead of 900 MB with a number | ram_engine.hpp:89, CPU dry run |
- The length does not matter: K/V and index keys for 1M are in the block from the start (ram_engine.hpp, describe()).
- What still grows (MEASURED, card 0 only): 6.5 MB at the first pass, then 176,128 B with EVERY pass, the same for 63 to 114 steps and for 12K and 1M. So it hangs on the pass, not on the words. Cause found 26 Dec: FlowVerify::DeviceWeights uploads its 174,080 B anew for every text; repair e75de995 (branch iq1m/text-weights, not in stack1). At this rate 409 MB down to the 64 MiB limit last about 2,300 passes (DERIVED). It matters for a server, not for a run.
- The runtime's 1 GiB: checked when the block is opened, against the free memory of the cards (kfd_runtime.cpp:740, host_preflight.cpp:154), in every mode, holder included (READ). It is an admission rule: what comes later uses part of it. Lowest really free: 996 MB of the card (DERIVED from the 476 MB). It stays untouched.
- **Gap:** the 64 MiB limit is judged only in runs with slot lists (iq_spec_decode.hpp:1303, `if (by_slots)`). An ordinary run with auto would never be checked.
- Repair: judge it in every --spec run. Test: a run without VJ_SPEC_SLOTS prints the line; a planted low value gives rc=1.

### 2. The default does not come by itself (CPU, stack/dry.log)
| setting | result |
|---|---|
| auto alone | 132 slots, not 188 |
| auto + VJ_IQ_CACHE_SPLIT=64:2498560, with and without p8 | 188 |
| the number 188 | refused, it is booked with 900 MB |
| VJ_IQ_CARD_LIMIT_GIB unset (30.2) | refused, with 36 slots too |
| VJ_IQ_DENSE_P8 unset | normal matrices |
- Repair: in --spec with the draft model, unset means auto, split 64:2498560 and p8 = 1; a named value wins; the start prints all three. If the card limit is not named, refuse as today. Arms from 100 on keep p8 = 3.
- Test: dry runs of every combination, as in book_dec2.sh, plus one planted fault per default.

### 3. --chat has no room for 188
- Tile buffers: 466.4 MB private + 75.6 mailbox + 144.2 Engram copies; reserve 938 MB, which contains a guess of 250 MB for the rest. Full slots: 56 fit, 57 refused. 36 full + 37 small = 73 fit (CPU).
- With p8 there are no Engram copies (0.0 MB, CPU), but the reserve stays 938.
- **The chat never prints its memory** (no SPEC-MEMORY line in chat1 to chatlong), so 250 MB is unproven.
- If the rest is as in --spec (130 MB) plus 79 MB margin, p8 needs about 752 MB: room for about 129 slots (64 full + 65 small) to 152 (36 + 116). DERIVED, not run through the program.
- Repair: print and judge the memory in the chat, then set the reserve from the reading. Test: run R1.
- Lending the tile memory past 16,384 words (clctx, slots16k) gives 64 + 192, but it is a larger build and pays 1 ms only from about 770,000 words on.

### 4. Lent slots are not given back: CONFIRMED (CPU, stack/newchat.cpp, .log)
Real Cache and KvTail, sizes of card 0, address and undefined-behaviour checks on:
| | usable lent slots |
|---|---|
| first chat, 1,200 words | 201 |
| the same at 1,048,000 | 0 |
| new chat in the same load, 1,200 words | **0**; with the repair 201 |
| the new chat at 262,144 / 1,048,000 | with the repair 147 / 0 |
- Cause: reserve_context() returns at once if end <= high_water (ram_cache.hpp:164-166), and nothing lowers high_water. restart() keeps it on purpose.
- Repair tried: Cache::reopen(), 8 lines (stack/reopen.diff). It refuses with an open lease, waits for guesses under way, puts taken slots back. No copy went into rows in use in the test.
- Still to write: the call at the start of a new text (empty_target, after reset_sequence), **after waiting for all three cards**, since a late K/V write of the old text would otherwise land in an expert. Not for a KeptState without its own K/V rows (used by --long).
- Test: newchat.cpp as a unit test, plus the third chat of R1.

### 5. p8
- Exact: own steps bit-equal in all six combined loads (MEASURED). Those ran with p8 = 3. **p8 = 1 with these decode kernels has never run on the cards.** Loading is the same code (r64_in_place), and the launch lists of the default with p8 were byte-identical to dec1 with the ship sets and p8 in 24 of 24 lists (the lane's dec2/lists.log).
- The 8-bit prompt products cannot read p8 and refuse before the first launch (tile.hpp:587).
- **On main or a server this costs nothing extra:** there the prompt has to run in normal math anyway (VJ_IQ_PROMPT8=0, the bundle check gave no pass; clctx NOTES).
- In the test version it costs 1.65 s per 1,200-word message (3.75 against 2.1 s, MEASURED). p8 saves 0.295 ms per word at 1,200 (pays.log), so it pays from about 5,600 written words per such message (DERIVED). For short chats there: no.
- Never on the cards: the prompt kernels on p8 (SIMULATED 1 to 2 % faster) and a chat on p8. Test: R1.

### 6. A chat cannot start from a long state
- Today: refused above 16,384 words (iq_chat_run.hpp:39). Reading there goes six words a step, about 26 ms per word: 107 min to 256K, 449 min to 1M (clctx forecast.log).
- **Two places are enough** (stack/chat_state.diff):
  1. the limit in ChatPlan::read;
  2. the time for the state check: `min(text,room)-known` goes below zero and becomes a huge number, so the chat ends with "not every message had time".
- CPU: with both, chats behind a state at 262,144 and 1,047,552 pass on the stand-ins (463 checks, 0 failed); without the second, both fail. Dry runs with p256k and p1m (a real tail on a built state): rc=0, p8 on and off.
- The first message needs 128 words, so that the draft model's window is filled.
- **Does the stack help anyone outside the test tool? Today no.** There is no server program (clctx NOTES, "MISSING"), and a chat cannot keep its own state in a file. With the repair a chat can go on from a long state that something else made. Real use also needs saving the state after a message (KeptState::take and save exist) and a faster way to read past 16,384 words.

### 7. Texts
- p12k prose carries every decision; the man pages gave 0.35 ms from 64 to 188 slots (slotstwo1m) against 2.33 on prose. Slot gains depend strongly on the text.
- Needed: at least two more prose texts, read for real to about 12K words, kept, and moved to 256K and 1M with iq_far_state (CPU).
- "Another word" with a gap above 0.15: one 188-slot pass on the man pages (0.163), but also three passes of today's arm at 1,047,936 (0.247). Not special to the stack; cause open.

### 8. Not looked into
auto together with the weight holder; several chats kept on the cards at the same time (not supported today).

## Proposed default per mode
| mode | slots | p8 | when |
|---|---|---|---|
| --spec with draft model | auto = 188 (64 + 124) | on | after run R2 |
| plain steps in the same load | the same 188 | on | with it |
| plain without the draft model | 36 as today | on | later: 1,181 slots would fit (CPU), its own comparison |
| --chat short (up to 16,384) | 36, later what R1 allows | on for main/server, off in the test version with the 8-bit prompt | after R1 |
| --chat long | what R1 allows, about 129 to 152 | on | after R1 |

## Forecast, us saved per step on top of the new decode default
| mode | 12K | 256K | 1M |
|---|---|---|---|
| --spec drafted: slots (MEASURED waits, mix of rows) | 1,081 | 693 | 3,517 |
| --spec drafted: p8 | 715 to 898 | 382 to 954 | 372 to 827 |
| **sum** | **1,800 to 1,980** | **1,080 to 1,650** | **3,890 to 4,340** |
| of a step of (ms) | 26.4 | 24.5 | 27.8 |
| plain: slots, ESTIMATE | 300 | 300 | 1,300 |
| plain: p8 | 238 to 344 | not shown | not shown |
| --chat short: 36 to 73 slots, SIMULATED | 30 to 120 on four long texts | - | - |
| --chat long: 36 to 73 slots, SIMULATED on p12k | - | not calculated | 670 |
| --chat: p8, if it acts as in --spec | 715 to 898 | 382 to 954 | 372 to 827 |
- p8: low value = clctx (DERIVED, slots16k/forecast.log), high value = whole-model runs dmodel2 / dmodel256 (MEASURED; the first column at 1,200 words).
- Speed at 1M: 75.6 tok/s x 1.16 to 1.18 = **88 to 90** (DERIVED). The combined runs MEASURED 87.7 as the mean of two places (83 to 93), 90.5 at the place of the 75.6.
- Plain slots: the plain passes waited 650 / 785 / 1,848 us in all with 36 slots, so these are upper limits; the estimate takes the share that drafted steps saved.
- The slot simulation was wrong at 12K and 256K before (forecast 0 and 135, measured 1,081 and 693), so the simulated chat values may be too low.

## Order of work
**A. At once, CPU only** (one branch on the audited dec commit):
 1. defaults of point 2, for --spec only
 2. memory judged in every --spec and --chat run (points 1, 3)
 3. reopen() with the wait for the cards (point 4)
 4. chat behind a long state (point 6)
Each with its test and planted faults, then clctx's audit.

**B. Card runs, one load each**
| run | what | decides |
|---|---|---|
| R1 | --chat, p8 = 1, VJ_IQ_PROMPT8=0, 36 slots: short chat; chat behind p1m (a real tail on a built state); the short chat again. Dry run rc=0 (stack/dry_run1.log) | does p8 work in a chat, prompt speed on p8, the chat's real memory and so its slots, slots given back, speed of a chat at 1M |
| R2 | --spec behind p1m (a real tail on a built state) with no setting named for slots, split, p8 | the default itself: 188 slots, p8 = 1, memory line, fetches and wait per word |
| R3 | read two more prose texts to 12K and keep their states. The program for the tiles cannot save a state yet (small addition) | texts |
| R4 | 36 slots + normal matrices against the default on the new texts at 1M | whether the gain holds beyond p12k |
R2 can come first; --spec does not wait for R1. After R2 the --spec default can go in; R4 may lower the forecast, but slots and p8 change no result.

**C. For the user**
 1. A real text of 1M words takes about 7.5 h of card time in many loads. Without it every number at 1M is one of a real tail on a built state, and the tables should say so.
 2. Whether a server program, or saving a chat's state, comes next. Without one of them the 1M speed exists only in the test tool.
