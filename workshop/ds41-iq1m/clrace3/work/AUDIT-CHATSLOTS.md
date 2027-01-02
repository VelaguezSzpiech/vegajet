# Audit: expert slots of a chat (clctx, iq1m/clctx-chatslots 746a6dad..078823f1, proof chat-auto-1m ff78e49d), 2026-12-26
CPU only, read only. Own programs were in /dev/shm and are deleted.

## 1. Build
- MEASURED: I compiled the three own files again from 078823f1 with the flags of build.sh and linked: `iq` is byte-equal to chatslotsf/iq (sha256 9c5e5850...). The commit file set by hand is therefore true.
- clctx has meanwhile built chatslotsf2 from 078823f1; its iq and all its objects are byte-equal too. chatslots.sh now uses chatslotsf2. Its check.sh was still running when I looked (first four tests rc 0).

## 2. Off by default
- READ: without `auto` the reserve, the 250,000,000 of the tile check and the slot numbers are the old ones; --spec with auto passes the same reserve as before. The shard formula moved into chat_tiles() and is the same.
- MEASURED by clctx (check.log, chatslotsf, same program): whole dry-run output equal with p8 on and off, against 7381bece, not against 746a6dad. The difference between those two is the margin check only (READ). No card run of the off path exists with this build; the two s36 loads are that run.

## 3. Memory
- MEASURED: highest use beside the big block in eight chat logs 671,453,184 bytes (card 0), lowest 665,071,616: 6.4 MB apart. Inside: first tile message (6.5 to 7.0 MB), index split, draft model, up to six texts, state check, save. After the first tile message it grows by 4 KB at most.
- DERIVED: 87.7 MB free at the lowest point, 20.6 MB above the limit of 67.1 MB, three times the spread. Not too tight. Cards 1 and 2 have about 16 MB more.
- More slots do not raise the use beside the block: 125.7 MB with 188 slots (steptrace1, --spec, no tiles) against 129.5 MB at most in chats without tiles.
- READ: 31.5 GiB is our own limit; about 608 MB are physically free at that point. Falling under 64 MiB ends the program with an error at the end of the run; it does not crash a card. The 1 GiB of the runtime is checked for the big block only and is kept there.
- OPEN, my own P3: no reading stands behind the margin check. INFERENCE: it adds nothing, since it uses the same targets and steps as messages and state check. Not proven until one card_memory line stands behind it. No obstacle for this run.
- Not measured: more than six texts in one load.

## 4. Lent and small slots together
- MEASURED on the CPU, own program, real Cache and real layout (48 full + 92 small + 808 lent on three cards): short chat, stored state at 1,047,552 words, short again, one chat growing to 1,048,576, all twice. 118 steps, 439,479 leases, up to 36 experts of a layer and two tile groups of 18 at once. No copy into K/V rows in use, no slot used twice, no refusal; slots do not overlap. Lent slots 808, 0, 808, 0.
- Counter-check: without reserve_context the same program reports 47,629 bad copies.
- READ: a new text waits for all three cards before the lent slots come back.
- 188 slots with 795 lent ones have run on the cards with --spec (comb12). 48 + 92 in a chat has not; chats 1 to 3 of this run are exactly that case.

## 5. The claim of 2,040 us
- It is an honest lower claim, not a way around the gate. The gate gives credit only up to the time its model holds in the named block (2,041); the claim keeps to that, gets 1,307 after the discount and needs 1,000. The proof says so itself and leaves the forecast in the text.
- But 2,040 is the size of the block, not a calculated lower bound. It should be called that. The gate's model lacks most of the RAM wait at 1M (2.0 ms against 4 to 6 measured); that belongs on the gate's list.
- The forecast of 3,081 to 3,789 is too high for THIS run. DERIVED: waits behind 1M in ms1_r1, r1b, r1c are 4,204 / 4,513 / 4,914 us per step; 64 % saved in comb1m x 0.88 gives 2,360 to 2,760 us. The claim is still below that. Expect about 2.5 ms, and do not read 2.5 as a miss.

## 6. Reader
- Own test passes (11 cases). Noise, MEASURED between three real loads with 36 slots (different builds): wait 201, 527, 765 us apart at the same mix, median step 0.08, 0.68, 0.82 ms.
- Planted (real logs, saving put in by hand; each log stands in several places, so the counts are not independent): no saving 0 false passes of 36; 1,000 us true passes 21 of 36; 1,500 us 30; 2,500 us 36.
- Heat: hardly touches the wait, but can move the median step. The order s36, auto, auto, s36 cancels a steady drift. The reader does not show temperatures.
- Other texts: the questions are the same, the answers part. The mix of rows is evened out, the experts per step are not; that is inside the noise above.
- P3: the same log given twice (auto or s36) passes. Refuse equal files, and print the line "peak memory C" of each log.
- Two loads can decide, if written down BEFORE the first run (the proof says four, so its refuted_if needs the same sentence): s36 and auto pass all function rules, wait at least 2,000 us lower and median step at least 1.2 ms lower (2.6 and 1.5 times the largest noise seen) = accepted. Anything else: the other two loads and the rule as it stands. At 2.5 ms expected, the second pair may well be needed (4 of 6 planted pairs reached 2,000).

## Findings
- P1, P2: none.
- P3: (a) card_memory line behind the margin check; (b) reader accepts the same log twice; (c) call 2,040 the block size, and expect about 2.5 ms in this run.

VERDICT: PASS, may go to the cards. Nothing has to change before the run except the two-load rule, if it is wanted.
