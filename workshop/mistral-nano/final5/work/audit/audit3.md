# Independent audit — round 3

**Candidate:** `c53b6076d0fd92931f665d127842d2961fa1405b`, `m5n/final-gate`  
**Scope:** Read-only source review, independent CPU compilation, code-object inspection, arithmetic tests and historical log analysis. No GPU or engine execution.

Paths are relative to `final5/src` unless otherwise indicated.

## P0 — Wrong output or data loss

### P0-1 — `finals` can truncate an unintended file

**Confidence: High. Reproduced in an isolated CPU test.**

`tools/m5n/vj_m5n_engine.cpp:1868–1874,1983–1985,2047–2051`

`field()` searches for the first occurrence of `"finals"`, including JSON **values**, then consumes the value following the next colon. The new truncation operation makes this destructive.

I independently compiled the exact parser function and obtained:

| Valid request | Parsed output filename |
|---|---|
| `{"id":"finals","spec":"off","ids":[1],"max_new":1,"finals":"wanted.f32"}` | `off` |
| `{"id":"finals","source":"notes.txt","ids":[1],"max_new":1}` | `notes.txt` |

The second request contains no `finals` field at all. An existing writable `notes.txt` would be truncated and replaced with binary hidden states.

The triggering naming collision is uncommon, but the wrong destination is deterministic. This is a new data-loss consequence of `952a7e6`, not a theoretical hardware concern.

## P1 — Serious outstanding risks

### P1-1 — Tagged-cell atomic visibility remains unproven

**Round 1 P1-1: OPEN. Confidence: High regarding the assumption; low regarding actual failure frequency.**

`ops/kernels/m5n/vj_m5n_ar.hiph:25–40`  
`ops/kernels/m5n/vj_m5n_glue_abi.hpp:33–39`

The receiver still validates only the upper tag. A new upper dword paired with an old lower dword silently substitutes one or two FP16 values from a previous exchange.

All three relevant g3 objects (`ar_mix`, `multi`, `overlap`) emit aligned `global_store_dwordx2` and `global_load_dwordx2` with `glc slc`. This is favorable, but not a hardware atomicity guarantee.

No observed tear. The practical risk appears low on the tested installation; the logs cannot establish a numerical failure probability.

### P1-2 — Timeout handling remains nonuniform

**Round 1 P1-2: PARTIALLY FIXED. Confidence: High for the source defect; medium for a resulting hang.**

`ops/kernels/m5n/vj_m5n_ar.hiph:35–40,110`  
`ops/kernels/m5n/vj_m5n_ar_mix.hip:18–32`  
`ops/kernels/m5n/vj_m5n_multi.hip:121–136`  
`ops/kernels/m5n/vj_m5n_overlap.hip:27–60`

A partial tile delivery can still cause individual lanes to return while others execute wave reductions and workgroup barriers. Ordinary status writes are still mixed with atomic reads.

This requires an exchange failure first. It is unlikely during healthy operation, but can turn a recoverable communication timeout into a stalled kernel or unreliable failure recovery.

### P1-3 — Queue shutdown is improved, not guaranteed

**Round 2 P1-1: PARTIALLY FIXED. Confidence: High.**

`tools/m5n/vj_m5n_engine.cpp:1120–1133`  
`tools/m5n/m5n_hsa.hpp:25–28`

The engine now requests inactivation of all three queues before a timeout exit. This addresses the previous unconditional exit with potentially live queues.

However:

- Status words are read before inactivation, potentially while kernels are still writing them.
- No inactivation return value is checked.
- The installed ROCr library's `AqlQueue::Inactivate()` at `0xba590–0xba5be` discards the underlying queue-destruction result and returns success.

Consequently, a failed driver-level teardown is not distinguishable from successful shutdown here. Residual risk is confined to exceptional queue or driver failures; no such failure was demonstrated in g3.

### P1-4 — Attention vector alignment remains invalid

**Round 1 P1-3: GDP FIXED; ATTENTION OPEN. Confidence: High for the violation; low for failure with the current compiler.**

`ops/kernels/m5n/m5n_abi.hpp:80–81`  
`ops/kernels/m5n/vj_m5n_attn_body.hiph:129–142,217–218`

I confirmed `alignof(uint4)==16` using the candidate's gfx906 compiler. The 132-byte indexer and 264-byte query strides still produce misaligned `uint4` accesses.

The generated instructions appear to tolerate these addresses on this target. The source nevertheless permits compiler-dependent incorrect attention results. Exposure is routine; actual demonstrated corruption is absent.

GDP's corresponding strides are now correctly aligned at 548 and 528 floats (`vj_m5n_gdp_prefill.hip:421,522`).

## P2 — Minor defects

- **Unchecked output initialization.** `vj_m5n_engine.cpp:271–275,2049`: the temporary truncating stream is never checked. A failed truncation followed by successful append could retain previous rows. The comment at `2039` also incorrectly warns that decode rows will be appended. **High confidence.**
- **Duplicate LDS writes persist.** `vj_m5n_moe_body.hiph:131–139,383–395`: with `nchunk=1`, threads 0 and 64 can both write activation element 64. Same source value, inherited behavior, no demonstrated numerical regression. **High confidence.**
- **Test hook accepts malformed values silently.** `vj_m5n_engine.cpp:1946`: unchecked `strtoul` and narrowing can make an intended boundary test exercise a different starting value. No production correctness failure found from this hook. **High confidence.**

## Previous blockers and fix review

| Finding | Disposition | Evidence |
|---|---|---|
| R1 P0-1 — stale tagged cells | **Fixed** | `vj_m5n_engine.cpp:833–841,850,959–960,1692–1697,1711–1713` |
| R1 P0-2 — Split-K scratch race | **Fixed** | `vj_m5n_engine.cpp:676–689`; both split product and reduction carry barriers |
| R1 P1-1 — eight-byte visibility | **Open** | P1-1 above |
| R1 P1-2 — timeout recovery | **Partial** | P1-2 and P1-3 above |
| R1 P1-3 — vector alignment | **Partial** | P1-4 above |
| R2 P0-1 — dormant exchange flags | **Fixed** | `vj_m5n_engine.cpp:1723–1738` |
| R2 P1-1 — exit with live queue | **Partial** | P1-3 above |
| R2 P1-2 — prompt-only finals | **Fixed for correctly parsed paths** | `vj_m5n_engine.cpp:1654–1667,2047–2061`; separate new P0-1 |

### Sequence renewal

**No new counter defect found.**

- Raw ahead-recordings are discarded before renewal. `seq` and `used` return to their submitted snapshots; speculative recording never advances `seq_p`.
- There **can** be recorded work: narrow MTP cache appends remain pending after `mtp_append()` (`m5n_spec_engine.inc:110–129`; `vj_m5n_engine.cpp:1745–1749,1812–1817`). They contain no exchange. Renewal's `flush()` submits and drains them before clearing flags.
- Both allocations are completely covered: **12,288 bytes** of decode flags and **24,576 bytes** of prefill flags per rank.
- `seq`, `seq_done` and `seq_p` reset together. Leaving `used` and `used_done` independent is correct because tagged cells themselves are not cleared.
- The `2³⁰` threshold leaves ample headroom for a complete 32,768-position request before reaching the signed-comparison danger boundary.
- `VJ_M5N_SEQ_START=0x3ffffff0` is suitable for exercising renewal. No `final5/work/*.log` was available to confirm that execution.

### Finals scope

Warm-up is excluded, incompatible reference/probe/dump requests are rejected, and the writer is cleared immediately after measured prefill. Both narrow and wide paths capture the correct hidden buffer. Speculative verification and rejected rows no longer append to it.

### GDP mirror reduction

**Round 2 P2-1 fixed.**

`ops/kernels/m5n/vj_m5n_gdp_prefill.hip:63–69,583,598`

The four partner permutations correspond to XOR masks `1,2,7,15`. Each stage combines disjoint equal-sized groups with identical rounding trees.

I confirmed both mirror instructions in g3 and independently tested 10,001 FP32 rows, including round 2's counterexample. Every row produced bit-uniform lane results.

## Gatefix merge and build integrity

**PASS. High confidence.**

- The kernel patch from `9175ba9..32e599c` is byte-for-byte identical to `952a7e6..c53b607`.
- Independently rebuilt all **21 `.co` files, 21 `.hsaco` bundles and the host executable** using the supplied compiler. Every artifact matched g3 byte-for-byte.
- Compared host and gfx906 record layouts, including nested field offsets, against code-object metadata. No argument-layout discrepancy found.

Changed objects relative to `final4/work/w2`:

| Object | Relevant kernarg sizes, bytes |
|---|---|
| `vj_m5n_attn_down.co` | 128 |
| `vj_m5n_gdp_prefill.co` | 144, 152, 160 |
| `vj_m5n_moe.co` | 40, 64, 72, 180 |
| `vj_m5n_multi.co` | 864, 392, 344, 376 |
| `vj_m5n_overlap.co` | 352, 424 |
| `vj_m5n_stage1.co` | 392 |

Dispatch references: `vj_m5n_engine.cpp:317–386,783,963–974,1020–1062,1260–1265`. ABI definitions: `vj_m5n_stage_abi.hpp:14–66`, `vj_m5n_set_abi.hpp:12`.

No stale kernel, dropped gatefix change or incompatible kernarg layout detected. This establishes build consistency, not GPU numerical certification.

## Torn-cell exposure and detectability

I matched completed result records to request JSONL, accounting for cell enablement, six versus forty layers, chunk widths, verification histograms, unverified drafts, raw references and warm-ups. Pre-cell builds and flag-only requests were excluded.

A full-model one-row trunk forward exchanges:

`6 × (72 × 1024 + 20 × 256 + 8 × 768) = 509,952 cells`

The factor six counts three senders and two destinations. Multi-row forwards exchange 571,392 cells per row. Wide fast prefill uses flags instead.

Sources: `core/m5n_model.hpp:27–33`; `vj_m5n_engine.cpp:848–858,956–974,1457–1519`; `vj_m5n_multi.hip:111–136`; `vj_m5n_overlap.hip:14–60`.

| Historical workload | Estimated peer cells |
|---|---:|
| `wins/work/edge.log` | 11.24 billion |
| `wins/work/needle.log` | 11.22 billion |
| `wins/work/fresh32.log` | 8.43 billion |
| `wins/work/full29.log` | 7.76 billion |
| Other cell-enabled wins logs | 2.59 billion |
| `final/work/*.log` | 2.59 billion |
| `final4/work/*.log` | 0.43 billion |
| **Total** | **44.26 billion** |

Approximately **354 GB of tagged peer writes**, across 322 completed cell-enabled result records plus inferred reference and warm-up work.

**Direct evidence:**

- Flag versus cell: 992 generated IDs matched across four paired runs (`cells.log:447,848,1249,1650`; `full40.log:100,197,294,391`). Those cell-enabled arms represent approximately 180 million exchanges.
- Raw versus speculative: **74 matched comparisons, 13,360 generated IDs, zero differences** across `full29.log`, `fresh32.log`, `needle.log` and `final/work/real.log`.

**Visibility:** A single tear generally substitutes one latent contribution or two of 3,072 mixer coordinates on one receiving rank. That can perturb normalization, routing and later recurrent state without changing the winning token. A close logit or routing boundary can amplify it into a visible divergence. A tear confined to a rejected speculative row or draft computation can remain entirely invisible in generated IDs.

The evidence argues against frequent, conspicuous corruption on the tested machines. It does **not** establish 44 billion independently validated transfers, prove eight-byte atomicity, or justify a per-cell statistical failure bound. Neither the protocol nor the logs directly detect tearing.

The original stale-tag and dormant-flag counterexamples are resolved. The new destructive `finals` parsing interaction and outstanding correctness risks prevent release approval.

RELEASE: FAIL
