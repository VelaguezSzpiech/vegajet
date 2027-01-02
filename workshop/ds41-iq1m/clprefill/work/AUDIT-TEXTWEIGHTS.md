# Two audits of clrace3's work, 26 Dec 2026 (read only, CPU only, no commit)

## A. iq1m/merge-stack1 94e42954..1ac847c0, build stack1g: line SPEC MATRICES in --chat
- Change (READ): the printing block of --spec became the function matrices_told(), same format string, same place in --spec; --chat calls it once behind loading, before the first card-memory reading. core/ is untouched.
- What it counts (READ): the table dense_r64::images().at, filled when the loaded image is handed over, one entry per matrix part, by the same rule (dense_r64::blocks) by which the loader packs a part as p8. Every launch chooses its p8 kernel from this same table.
  So it is not a repeat of the switch, but it also does not read bytes on the cards: a wrongly packed matrix would be counted. That is caught by the state checks, not by this line.
- --spec unchanged: TESTED, all objects of stack1f and stack1g are byte-identical except iq_prefill_decode.o; the builder's lists are 36 of 36 byte-identical (his log, not repeated). READ for iq_prefill_decode.o: only the block moved into the function. ms1_r2 of stack1f still counts.
- r1_read.py: the only change of a rule after ms1_r1 is an optional "(K new words)"[quote removed]"rules unchanged" for the step before). The new pattern matches everything the old one matched and more, and a match can only fail a run: stricter. Its self-test passes, 33 cases (TESTED).
- ms1_r1b (stack1g, run in the meantime) has the line 120 120 120; r1_read.py run by me on that log: PASS on all rules (TESTED on the log).

VERDICT A: PASS

## B. iq1m/text-weights e75de995 (parent 1ac847c0): small weights stay on card 0 for the next text
Method: own program on the recording stand-in device with the real backend and the real step, built from both sources. Every weight vector has other random values. Six texts (four in a row, two alive in turn; 1 to 6 rows; at 1,200, 262K and 1M), then faults.

- **Same launches with ALL argument words** (TESTED): card, kernel, barrier, grid and every 32-bit word, pointers as buffer and offset, all weight copies treated as one: 87,326 launches (normal) and 89,214 (p8) equal between old and new. A changed scalar and a shifted weight pointer are seen by this comparison.
- **No growth** (TESTED): one copy for six texts, before six. In the real logs the old growth is 176,128 bytes per text; in the chats 4 to 12 KB more appear at one reading, these are not from here and will stay.
- **Key** (TESTED): all bytes are compared, no checksum. The lowest and highest bit at the first, middle and last word of all ten vectors (60 cases) and two exchanged vectors: each time a copy of its own with the right bytes. Arms and matrix forms do not enter these weights (READ).
- **A card still reading the old copy** (TESTED/READ): other weights always go to new memory, never over the old copy; the older text still reads its own unchanged copy. Kernels only read it. Alternating weights would grow as before; the engine loads one set only.
- **The missing wait** (READ): it waited for card 0 only and gave its argument slots free. empty_target() waits for all three cards before a new text; putting a state back waits by its own uploads; the tile reader waits at its end. Step behind step, and step behind tiles in later messages, always ran without this wait.
  Exception: with VJ_SPEC_STACK=off empty_target() does not wait. Then a first step follows the last one of the old text like any step within a text. No fault found, not shown on cards; that switch is not the default.
- **--spec, --chat, tiles, replays** (READ): all go through the same step_flow_m6 and its workspace; the tile step does not use these weights.
- **Two sessions alive** (TESTED): equal address, right bytes behind every step, in turn.
- **First upload fails** (TESTED, memory refused and copy refused): step refused, nothing kept, the next one works. A later failure with other weights leaves the kept copy valid.
- **End** (TESTED): the backend forgets address and bytes together with the memory; a second shutdown is harmless.
- **Own planted faults**: compare size only, compare the first 4 KB only, write over the old copy, keep before success, never keep, shifted pointer: 6 of 6 caught.

Not shown: anything on the cards; the time of the first step of a text. One card check is enough: with the next run on this build, `this process alone` of card 0 must not grow by 176,128 per text.

VERDICT B: PASS
