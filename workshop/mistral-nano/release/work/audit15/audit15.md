## Audit 15 — `8a3dabe`

**P0 from audit 14 — CLOSED.**  
`release/src/tools/m5n/nano.py:59–70`; `release/src/tests/test_m5n_nano.py:13–16`

CPU regression tests passed with the real tokenizer. Literal `[THINK]` and `[/THINK]` survive correctly. Replayed both previously recorded truncated answers successfully.

**P2 — Retry loop exceeds the advertised waiting time.**  
`nano:11–18`

Six attempts of 3,600 seconds can wait over six hours, not one. The final failed attempt also sleeps eight unnecessary seconds. Exit codes are otherwise preserved through `PIPESTATUS[0]`.

**Ctrl-C and duplicate-server risk — PASS.**  
`nano:14–15`; `release/work/live/nano.txt:21–36`

The live interruption returned code 1, ended in 0.3 seconds and released all three queues with zero errors. Neither interruption nor ordinary server failure triggers a retry. The two recognized queue errors occur before launch. Theoretical risk: the unanchored grep also matches arbitrary engine stderr; no observed instance.

**Theoretical formatter regression — non-leading reasoning marker.**  
`release/src/tools/m5n/nano.py:64–68`; `release/work/live/one.log:3657`

A special `[THINK]` following ordinary tokens is exposed as answer content. Reproduced on CPU using recorded output, but that benchmark prompt lacks closing `[/INST]`. No occurrence established with a normally formatted local chat.

**Performance — decode verified; prefill attribution needs correction.**  
`HANDOFF.md:17–25,29`; `release/work/live/live.txt:2–35`

- Independently recomputed 214.0 raw, 271.5 MTP (1.27×), long-context rates and 511/548/718 aggregate tok/s. All compared output IDs match raw decode.
- Per-chat rates are averages over **active** lanes, not aggregate divided by configured lanes (`vj_m5n_engine.cpp:2602–2616`).
- The prefill figures come from `batch2/work/pre_real.log:147,312,477,642`, not the final live run. They support approximately 1,147/1,132.5/1,092 tok/s. The final live run measured 1,094 at 8,000.
- `promptcache/work/chk_real.log:38,41` supports 31.3/235.7 ms, not exactly 31/234 ms. The claimed 63–87 ms next-turn range is not independently established by the supplied live logs.
- Independently verified all 236 small-model and 49 real-weight answers and the stated cache-check counts.

No new P0 identified in normal local use. Read-only audit; no GPU or launcher execution.

LOCAL USE: PASS
