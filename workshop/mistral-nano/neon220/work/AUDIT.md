# Independent Round 6 audit — M5N raw M=1, TP=3, gfx906

**Both Round 5 findings closed. No P0/P1 blocker for a supervised three-card `gpuq` baseline.** This is an offline assessment, not a GPU lease, silicon qualification or promotion.

`m5n/neon-raw` at `16651a31adf36a54bdd5e9f4c22a4f7c3c1bed38` vs `26d396d`: clean tree and `git diff --check`. CPU only; no GPU commands, HSA initialization, builds or model loads. Source paths below are under `../src/tools/m5n/`.

## Round 5 closures

- **P1 stop latch — closed.** `vj_m5n_engine.cpp:65–68` asserts always-lock-free `std::atomic<int>`. The handler’s only operation is a release store; all reads use the acquire helper, including both FSM adapters. The engine ELF confirms a single aligned store at `0x17a20`. Repeating Round 5’s two overlapping process-directed USR1 sends with the compiled channel started in the dry engine hit the owner twice, never the consumer; the latch changed 0 → 1.
- **Test 11(g) — passed.** `m5n_flush_fsm.hpp:124–143` blocks INT/TERM/USR1 around thread creation and restores the caller’s mask. At all eight `kill(getpid(), SIGUSR1)` calls in `test_neon_m1_emu.cpp:1516–1548`, `/proc` showed owner `SigBlk=0`, consumer `0x4202`. Observed 8 deliveries, 0 wrong-thread hits, latch 1. This checks inheritance independently of the test’s ≥1 delivery assertion.
- **P2 plan truncation — closed.** `vj_m5n_engine.cpp:1339–1342` flushes, closes, then checks the stream. With regular memfd stdout and child `RLIMIT_FSIZE=4096`, `--dump-dispatch-plan /dev/stdout` wrote exactly 4,096 bytes, reported `failed to write full dispatch plan` and returned **1**. Limits 0 and 48,247 also returned 1; 48,248 and unlimited returned 0 and matched `dispatch_plan.json` byte-for-byte.

## P2 — harden mask error handling

`m5n_flush_fsm.hpp:131–143` proceeds if blocking fails and ignores restore errors. Simulating `EPERM` on block let 11(g) pass with both masks zero. Simulating it on restore in the dry engine left both masks and pending signals at `0x4202` with latch 0. These required injected errors, not observed failures of the valid Linux calls on this host. Fail `start()` on either error before `sys.init()` and assert the masks directly in the test.

## Regression checks

CPU emulator 1–9 and 11 passed (no Test 10 regeneration). Strict gate 25/25; 11 seals verified. Read-only compiler replay matched all 39 intercepted outputs and six `.co` hashes; all 11 controls passed. Across 24 histograms and 36 cases, no resource, ISA or dispatch drift. All 36 returned rc 2 `COMPILER_DRIFT` solely for missing `PROVED`; `--require-proved` correctly returned 1.

VERDICT: PASS
