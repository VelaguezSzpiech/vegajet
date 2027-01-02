# vj_holder: interface, version 1 (fixed 2026-12-24 by clload)
Shared: the routed experts on the three cards (S302: 29.19 GB per card). Every test still loads its dense tensors and the RAM experts itself (about 16 GB, once in memory, read through the page cache so that later tests find them there).
The memory is mapped WRITABLE in the tests (the driver has no read-only import): the check after every test is mandatory.

ARGS = `--model SHARD1 --place FILE --limit GIB` and the layout switches as environment (today VJ_IQ_PLANAR). Holder and test need the same values; the test takes its limit from VJ_IQ_CARD_LIMIT_GIB (default 30.2).

| Call | stdout | Exit code |
|---|---|---|
| `vj_holder --key ARGS` (no card, below 2 s) | `KEY <sha256>` | 0; 1 = arguments or files refused |
| `vj_holder --serve --sock PATH ARGS` | `HOLDER READY key=<sha256> load_s=<s>` | runs until stopped; without READY it ends with a code other than 0 |
| `vj_holder --check --sock PATH` | `HOLDER CHECK OK sec=<s>` or `HOLDER CHECK MISMATCH card=<r> piece=<i> count=<n>` | 0 OK, 3 mismatch, 4 a test is still attached, 5 holder unusable |
| `vj_holder --stop --sock PATH` | `HOLDER STOPPED released=<yes/no>` | 0 released, 4 a test is still attached (nothing done), 5 unusable or not released |
| test with `VJ_HOLDER_SOCK=PATH` | `HOLDER ATTACHED key=<sha256> attach_s=<s>` | **79** with `HOLDER MISS <reason>` |

CHANGED against the draft:
1. MISS is code **79**, not 75: guarded.py ends with 75 after a heat stop and 76 when the cards are too warm to start. The runner must be able to tell them apart (75 = stop everything).
2. Wrong key, wrong version, no holder, another test attached: MISS before a card is opened. A refused import can only be seen with the cards open: the test then releases its own buffers and also ends with 79.
3. `--check` and `--stop` answer 4 while a test is attached. The holder sees the end of a test, also a crash, by its closed connection; after the test process has ended, wait up to 2 s for it.
4. SIGTERM or SIGINT to the holder always ends it; its code is 0 only when no test was attached and the release was verified.
5. The holder's kernel comes from `mod/` beside the vj_holder program (`--mod DIR` to change).

Duties of the runner:
- Everything inside one gpuq job and below one heat guard. Holder and tests are children of the runner; the holder ends with its parent (PR_SET_PDEATHSIG) and by itself after 600 s (`--max-sec N`, at most 600).
- One test at a time. After each test: `--check`. Drop the holder (`--stop`, else SIGTERM, wait for its end) on code 3 or 5, on any test that ended by a signal or with 75, and on every fault message of the cards.
- After a MISMATCH the results of the test just run AND of no earlier one are doubtful: earlier ones were followed by a good check.
- After MISS: stop the holder first, then start the test without VJ_HOLDER_SOCK.
- Tests that change loading or blob layout run without the holder.
- Wait for READY without a short limit: the load takes 55 to 110 s depending on what else reads the drive.

Key: size, inode and time of the model files and their VERIFIED/SHA256SUMS text; placement file; card limit; list of all blobs with card, size and place; the finished bytes of one expert per kind of quantisation on all three cards. So a change of layout, cutting or VJ_IQ_PLANAR changes the key without anybody raising a version number.

## Switches that change the loaded bytes
`VJ_IQ_PLANAR` (0/1). Coming from the experts lane: `VJ_IQ_PLANAR_Q1`. Nothing else in this build. card.sh exports exactly these to gpuq-batch and the test.
VJ_IQ_LOAD_THREADS=0 asks for the old serial loader, which cannot attach: MISS. Card limit and placement come from the arguments. VJ_IQ_CACHE_SLOTS and kernel switches do not touch the experts.
The test computes its key from its own environment, files and finished sample bytes. A switch that one side does not know shows up as other sample bytes, so as a MISS.

## Card faults
Holder and test open the driver's event file for every card (page fault of their own process, reset of a card). An event ends the holder with 5, also while idle (seen within 0.2 s), and turns the result of the test into a failure (code not 0). On its own page fault the driver also ends the test with SIGSEGV: guarded.py returns 245.
Simulated on the CPU with a pipe in place of the event file; NOT yet seen with a real fault.
