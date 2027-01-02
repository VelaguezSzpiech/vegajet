# Independent audit — round 5

**Candidate:** `4d81c16`, build `t3`.  
Read-only review, independent CPU tests, gfx906 compilation and disassembly, and log recomputation. No GPU or engine execution. The rebuilt host executable and all six new or changed code objects match `t3` byte-for-byte.

## Ranked findings

### P0-1 — Output-path protection is incomplete

**High confidence. Parser defect reproduced.**

`tools/m5n/m5n_request.hpp:11–16,63–71`  
`tools/m5n/vj_m5n_engine.cpp:286–291,1990–1995,2216,2292–2294`

Both `finals` and `dump` now reject escaped destinations and non-string values. However, the parser accepts literal embedded NUL bytes in strings. My independent test produced:

```text
dump   parsed=1 accepted=1 path bytes=7 effective=out
finals parsed=1 accepted=1 path bytes=7 effective=out
```

This requires malformed JSON, but the engine accepts it. For `dump`, the NUL also hides the appended filename. If `out` is an existing regular file, `mkdir` fails silently and each tap opens and truncates that file.

Even valid requests can overwrite previous dumps by reusing a directory. Dump output follows symlinks.

`finals` is much safer: exclusive creation prevents ordinary overwrites, although closing and reopening by pathname leaves a theoretical file-replacement race.

**Fix:** Reject raw control characters, handle escaped keys consistently, check directory creation, and protect dump destinations against unintended overwrite.

### P1-1 — The synthetic GPU tests never exercise fast verification

**High confidence. Confirmed directly from the synthetic GGUF.**

`tools/m5n/vj_m5n_engine.cpp:541–542,637–648,756,2344–2350`  
`tools/m5n/m5n_synth.py:66–67`

Fast verification requires every trunk router to be exactly BF16-representable. The synthetic model's routers are random FP32 values. For example, block 3 begins with `0xbc4bb51a`, whose lower 16 bits are nonzero.

Consequently, `all_bf16` is false and `fast_m()` returns false throughout these synthetic runs. The result reports the **requested** flag, not actual dispatch.

All six synthetic check files reproduce exactly, but none establishes fast-kernel correctness, including the forced sparse-selection runs.

The real GGUF passes this guard: I checked all 29 router tensors.

### P1-2 — Byte identity is false for supported unequal down-chunk settings

**High confidence. Numerical difference reproduced; resulting token divergence theoretical.**

`tools/m5n/vj_m5n_engine.cpp:751–756,1055,2187–2193`  
`ops/kernels/m5n/vj_m5n_moe_m_body.hiph:129–144`  
`ops/kernels/m5n/vj_m5n_moe_body.hiph:426–451`

Raw decode uses `tune.down`; verification uses `tune.down_m`. The engine accepts unequal values, changing the floating-point reduction tree.

I ran the actual CPU-emulated down kernels with a constructed cancellation case:

```text
M=1, one chunk:   0x1p-22
M=2, two chunks:  0x1p+2 + -0x1p+2 = 0
```

The measured default is `1,1`, so this does not invalidate the supplied performance runs. Enforce equal chunk counts for exact speculation or narrow the guarantee.

### P1-3 — Release compiler gates remain unresolved

**High confidence.**

`ops/kernels/hsaco_gates.txt:1–8,1118–1122`  
`ops/kernels/m5n/vj_m5n_ar.hiph:36,105`

All 16 new kernel entry points pass the standalone 48-VGPR resource checks: maximum 48 VGPRs, zero scratch, maximum text 16,872 bytes.

However, they are absent from the mandatory manifest. The source gate also rejects the existing inline peer loads. The whole-build scan still finds the inherited 67- and 82-VGPR kernels, flat operations, and a scratch-spilling legacy GDP entry point that the engine does not select.

These are release qualification failures, not demonstrated fast-path numerical failures.

### P1-4 — Two inherited hardware risks remain theoretical

**High confidence in the assumptions; no observed failure.**

- `ops/kernels/m5n/vj_m5n_ar.hiph:25–45`: a torn eight-byte peer cell could expose a current tag with stale data, silently changing a result.
- `tools/m5n/vj_m5n_engine.cpp:1295–1309`: the driver teardown limitation from round 4 remains. Exceptional queue destruction failure may go undetected.

The new exchange kernels retain compiled timeout checks and sticky failure reporting.

## 1. Round 4 fixes — PARTIAL PASS

**Paths:** The original round 4 examples are fixed, including ordinary `dump` field validation. The request test passes and is registered with CTest. Universal protection fails for the reasons above.

**Alignment: PASS, high confidence.**

`ops/kernels/m5n/vj_m5n_attn_body.hiph:125–130,137,149,225,243–244`

Independent device compilation confirms size 16, alignment 4. Optimized LLVM IR specifies `align 4` for all 14 affected vector loads in `attn` and all five in `attn_down`.

The compiled instructions retain the original byte coverage:

- Indexer: stride 132, eight 16-byte loads covering bytes 0–127.
- Attention query: stride 264, sixteen 16-byte loads covering bytes 0–255.
- KV: stride 528, four loads per iteration covering the same two 128-byte key halves.

The scale locations are unchanged. Register allocation and scheduling differ, not the selected bytes. Round 4's alignment P1 is closed.

## 2. Fast MTP — CONDITIONAL PASS for the measured configuration

**High confidence in default greedy parity; not a universal proof.**

### Kernel and host review

| Area | Result |
|---|---|
| Q8 GEMV | Same integer dots, ascending per-lane accumulation and power-of-two reduction tree. |
| GDP | Same gate arithmetic, convolution history, recurrent updates and state-ring indexing. |
| BF16 router | Compiled products start with component Y, then fused X, Z, W, matching M=1. |
| Head RMSNorm | Compiled square accumulation starts with X, then fused Y, Z, W on both paths. |
| MoE | Same expert accumulation and router-order reduction at matching chunk counts. |
| Attention | Matching score contraction, causal visibility, chunk merge and sparse-selection ordering. |
| Exchange | Separate latent layouts 10–12; compatible mixer layouts; counters advance with actual cell use. |
| Rollback | Committed GDP position, KV visibility, previous hidden row and corrected MTP cache prefix agree. |
| Draft screen | Approximate candidate selection; exact candidate reranking. Only trunk predictions are emitted. |

Principal references: `vj_m5n_gemv_m_body.hiph:89–281`, `vj_m5n_overlap_m.hip:14–101`, `vj_m5n_gdp_stage.hiph:63–145`, `vj_m5n_engine.cpp:1045–1147,1634–1706,1742–1804,2041–2058`, `m5n_spec_engine.inc:113–139`.

I found no default-path buffer overrun, stale Q8 reuse, sequence collision or rollback defect. The eight-position GDP rings accommodate four speculative rows and three history positions. The 32,768-position checks and remaining-output clamp protect valid final steps; oversized requests fail rather than extending the cache.

Both flags default off. Existing dispatch remains selected when off, although the build now requires additional kernel files and allocates extra scratch.

### Evidence

| Evidence | Independent result | Limitation |
|---|---|---|
| `tests/m5n_fast_emu` | 317 comparisons passed | Source emulation, not GPU execution; adjusts M=1 contraction explicitly |
| Additional CPU cases | 47 comparisons at M=4, position 32764; 16 sparse comparisons passed | Synthetic data |
| `fast`, `fast64`, `t2`, `t2_64`, `t3`, `t3_64` | Each: 50 variants, 20 draft tests, zero failures | Fast verifier silently disabled |
| `real.log` | All 30 non-warm variants matched raw | `t1`, not final build |
| `real3.log` | Final `t3`: 14/14 prompt pairs, 3,200 generated IDs matched | Short real-weight contexts only |

The additional sparse CPU tests exercised M=2/3 crossing position 2048 and M=4 ending at 32768, including independent selection-order checks and scalar attention comparisons.

The draft-head emulator found the true best candidate in only two of four random trials, yet all candidate reranking comparisons passed. This is consistent with misses affecting acceptance rather than correctness.

`tests/m5n_fast_emu/fma_shapes.py:26–91` is useful but heuristic: it ignores control flow and loses some operand identities. It cannot certify equivalence alone.

**Still missing:** genuine fast-verifier GPU tests with sparse selection, real-weight M=2–4 beyond 2048, long-context rollback and near-capacity GPU tests, and wider prompt coverage. Sampling is neither implemented nor validated by this greedy speculation contract.

## 3. Confidence gate — PASS

**High confidence.**

`core/m5n_spec.hpp:82–138,165–204`

- Every bucket starts with four observations; updates preserve positive denominators.
- Timing division checks draft count and positive verification time.
- Draft depth remains 0–2; verification indices remain 1–4. Short-circuiting prevents the final-depth `more()` call.
- A discarded draft is never emitted without trunk verification.

The supplied CPU test passed. Additional sanitizer-enabled tests covering both policies, fixed depths 0–3, zero elapsed time, acceptance extremes and non-finite margins passed.

The gate can change output only indirectly if different verification widths produce different arithmetic, as in P1-2.

## 4. Performance claims — NUMBERS PASS; CEILING QUALIFIED

`../real.log:217–1264`, `../ceil.py:9–16`

Independent recomputation using 199 timed decode tokens per prompt:

| Prompt | Measured gated | Free drafts + foresight | Charged drafts + foresight |
|---|---:|---:|---:|
| Lighthouse | 1.159× | 1.518× | 1.368× |
| Bread | 1.300× | 1.746× | 1.558× |
| Letter | 1.222× | 1.601× | 1.437× |
| Rivers | 1.273× | 1.676× | 1.501× |
| Market | 1.116× | 1.574× | 1.419× |
| Sleep | 1.307× | 1.679× | 1.503× |
| **Mean** | **1.2296×** | **1.6324×** | **1.4644×** |

Measured draft cost was 0.3598 ms; verification costs for M=2–4 were 6.0716, 6.8743 and 7.5752 ms. The assumed 4.84 ms for M=1 is optimistic relative to speculative M=1 measurements of 5.0108 ms.

The newer `real3.log` independently gives **1.238×** on the original six and **1.233×** on eight additional prompts. The older gate in `real3old.log` achieved approximately 1.245× on both groups; there is no demonstrated speed improvement from recalibration.

**Is 2× out of reach?** Yes as a practical estimate under the observed acceptance distribution. No as a mathematical upper bound.

`ceil.py` reuses fixed-K3 conditional acceptance rates. Different choices of step boundaries can change those rates. Its charged model also pays for the first unsuccessful draft; genuinely perfect foresight could skip it, raising that estimate to approximately **1.54×**.

Perfect four-token acceptance at the stated costs would allow approximately 2.23×. Thus substantially better acceptance, cheaper verification, cheaper drafts, or a different proposal policy could invalidate the conclusion. A rigorous prompt-specific ceiling needs per-position draft outcomes and optimal segmentation, not aggregate acceptance counts.

## Release decision

Fix destructive dump handling and enforce the numerical conditions for exact speculation. Add an actual-dispatch assertion to the regression tests and exercise the real fast path above the sparse threshold. Resolve compiler qualification and explicitly accept or eliminate the inherited peer-visibility and teardown risks.

The measured short-context greedy results are credible. They do not establish unconditional exactness or release safety.

RELEASE: FAIL
