# Independent audit — Mistral 5 Nano

**Commit:** `c74d7e4093ab29626ab86322ce7268503e19c840`  
**Scope:** Read-only source review, inspection of existing compiled code objects, CPU-side arithmetic checks and recomputation from the original logs. No GPU or engine execution. No files modified.

Source paths below are relative to `/srv/dev-bulk/builds/m5n/final/src`. Benchmark paths are relative to `/srv/dev-bulk/builds/m5n/wins/work` unless otherwise indicated.

# Part A — Correctness

## P0 — Wrong output or hang

### P0-1. Re-enabling tagged exchange can silently accept stale cells

**Confidence: High. Counterexample established from the code.**

- `tools/m5n/vj_m5n_engine.cpp:822–841,947–948,1983–1986`
- `ops/kernels/m5n/vj_m5n_ar.hiph:15–35`
- `tools/m5n/m5n_hsa.hpp:209–212`

The layout counters advance even when `cells=0` or `half=0` prevents the corresponding cells from being written. The receiver accepts a cell solely by comparing its 16-bit tag.

**Ordinary wrap-around with cells continuously enabled is safe:** each layout overwrites every participating cell, and the previous use of the same bank has tag `current−2`, not `current`.

The runtime configuration switches break that invariant.

A concrete full-model counterexample, starting with zero-initialized cells:

1. Disable cells. Use a 32-token prompt and generate 1,457 tokens raw. This advances `kMix1` by `1456 × 44`.
2. Still disabled, use another 32-token prompt, fixed `k=1`, `draft_test=1`, gate off, `max_new=34`. The reference advances the counter by `33 × 44`. The scripted speculative run makes 18 single-row drafts and 18 two-row verifies.
3. The `kMix1` counter is now **65,534**, while its cells are still zero.
4. Re-enable cells and submit a one-row forward. The first two `kMix1` tags are 65,535 and **0**.

At the second exchange, both untouched peer cells already satisfy the awaited tag. A faster rank can consume zero payloads before either peer writes.

I independently checked the counter arithmetic. Actual corruption depends on inter-card timing, but the protocol permits it without reporting a timeout.

### P0-2. Split-K scratch is reused without a dependency barrier

**Confidence: High. Definite scheduling defect in the fallback path; actual manifestation depends on dispatch overlap.**

- `tools/m5n/vj_m5n_engine.cpp:418,646–693,734,1057–1058`
- `tools/m5n/m5n_hsa.hpp:311–317`
- `ops/kernels/m5n/vj_m5n_gemm_q8.hip:289–304,356–377`

`gemm()` passes `bar=true` only for its first segment. However, consecutive Split-K products share `s.sk_part`. The previous reduction reads that buffer while the next product is permitted to overwrite it.

For `--legacy-prefill --chunk 12`, the first GDP projection produces:

| Segment | Output width | Split-K | Scratch floats |
|---|---:|---:|---:|
| Q | 1,024 | 6 | 73,728 |
| K | 3,072 | 2 | 73,728 |
| V | 1,536 | 4 | 73,728 |
| Gate | 512 | 8 | 49,152 |

These are overlapping allocations, not independent products. The barrier preceding the reduction does not prevent the following non-barrier dispatch from overlapping that reduction.

The same issue applies to wide legacy attention projections, including the wide `--mtp-probe` path.

**The default fast prefill path does not exhibit this particular defect:** its concatenated products and explicitly ordered dispatches avoid this reuse.

## P1 — Serious correctness and recovery risks

### P1-1. The tagged protocol relies on an unestablished 64-bit BAR0 atomicity guarantee

**Confidence: High that the guarantee is required; medium that tearing can occur on this hardware.**

- `ops/kernels/m5n/vj_m5n_ar.hiph:25–35`
- `ops/kernels/m5n/vj_m5n_glue_abi.hpp:33–40`
- `tools/m5n/m5n_hsa.hpp:79,209–212`

The cell contains three FP16 payloads and one tag. Only the upper 16 bits are validated.

I inspected the existing `final/work/f1/vj_m5n_ar_mix.co`. It emits aligned `global_store_dwordx2 ... glc slc` and `global_load_dwordx2 ... glc slc`, rather than two explicit scalar operations. That is favorable evidence, but it does not itself establish atomic visibility of an eight-byte PCIe peer write against a simultaneous local GPU read.

If the upper dword becomes visible first, the receiver accepts the current tag with two old FP16 values. There is no independent validation of the lower dword.

The allocations explicitly request uncached VRAM, which addresses stale cache lines, not necessarily transaction atomicity.

**I found no evidence of an actual torn transaction in the supplied logs.** This remains an unresolved hardware correctness assumption, distinct from the demonstrated counter-wrap defect.

### P1-2. Timeout recovery is not uniformly safe

**Confidence: High for the control-flow defects; medium for an actual hardware hang.**

- `ops/kernels/m5n/vj_m5n_ar.hiph:31–40`
- `ops/kernels/m5n/vj_m5n_ar_mix.hip:18,28–32`
- `ops/kernels/m5n/vj_m5n_multi.hip:119–134`
- `ops/kernels/m5n/vj_m5n_mix.hiph:62`
- `tools/m5n/vj_m5n_engine.cpp:1107–1116`

The cell timeout is per lane. A partially delivered tile can therefore cause some lanes to return while others proceed to wave reductions and workgroup barriers. Unlike the prefill exchange, this path has no workgroup-wide failure decision. It also mixes ordinary writes to `status` with atomic reads.

Separately, `join()` waits on each rank once. If rank 0 exceeds its deadline, it waits on the other ranks but never reconfirms that rank 0 drained before calling `die()`. The comment promising that no peer can still be writing is stronger than the implementation.

The timeout arithmetic itself is correct: 50,000,000 ticks at 25 MHz is two seconds, and 1,250 ticks is 50 µs.

### P1-3. Misaligned vector accesses in GDP prefill and attention

**Confidence: High for the alignment violations; medium for resulting numerical failure on gfx906.**

- `ops/kernels/m5n/vj_m5n_gdp_prefill.hip:386–387,418–422,439–458`
- `ops/kernels/m5n/m5n_abi.hpp:80–81`
- `ops/kernels/m5n/vj_m5n_attn_body.hiph:129–142,217–218`

The installed HIP vector definitions give `float4` and `uint4` 16-byte alignment.

- GDP recurrence uses an LDS token stride of 546 floats, or 2,184 bytes. Odd token offsets are eight bytes off the required alignment, yet accessed through `float4*`.
- Attention casts 132-byte indexer rows and 264-byte query rows to `uint4*`. Many of those rows are not 16-byte aligned.

These are real source-level alignment violations. The existing compiler and card may tolerate the generated accesses, but the source does not establish that guarantee. I cannot attribute the historical sparse-attention discrepancy to them without further evidence.

## P2 — Minor defects

### P2-1. DraftGate confidence is not the true top-two logit margin

**Confidence: High.**

`tools/m5n/vj_m5n_engine.cpp:1563–1579`  
`core/m5n_spec.hpp:80–106`

Only the best token from each vocabulary shard reaches the host. If the two highest logits belong to the same shard, the computed margin is too large.

This can distort gating and confidence calibration, but does not bypass trunk verification or directly change the greedy answer.

### P2-2. EOS can leave the generic speculative backend overcommitted

**Confidence: High; not active in this benchmark executable.**

`core/m5n_spec.hpp:172–186`  
`tools/m5n/vj_m5n_engine.cpp:2030–2032`

Rollback commits `a+1` rows before the emission loop checks EOS. If EOS occurs inside an accepted prefix, the backend can retain positions beyond the returned sequence. Acceptance statistics also count those positions.

The engine deliberately supplies an empty EOS list for benchmarking, so this does not explain any supplied result.

## Areas checked without a further blocker

| Area | Assessment |
|---|---|
| DraftGate dropped drafts | Correct. Even when the first draft is dropped, the draft block already wrote the pending token's valid cache row. `drafted` correctly distinguishes this from no draft. |
| Partial acceptance | Correct. `vj_m5n_engine.cpp:1774–1782` rebuilds later accepted draft-cache rows using trunk hidden states. Rejected future rows are excluded by position. |
| Hidden-state double buffer | Correct. `vj_m5n_engine.cpp:1594` and `m5n_spec_engine.inc:93,120,129–130` preserve the preceding committed hidden row across the next forward. |
| Prompt tails and fresh requests | No indexing defect found for tails of 1–4 or 5–31 rows. GDP finish writes the last eight convolution slots; decode reads the preceding three. Fresh position zero and `hzero` prevent inherited history. |
| 2,048-token switch | Correct causal indexing. A crossing batch may compute scores for all rows, but each row independently selects dense versus sparse attention. Indexer keys are populated before the switch. |
| Context capacity | 32,768 positions. Valid requests satisfy `prompt_tokens + max_new − 1 ≤ 32768`. The limit is checked before each forward, although oversized requests fail late rather than at request admission. |
| Prefill exchange | Four uncached banks, separate sequence, payload drain, workgroup barrier, system fence, release publication and acquire polling are present. No ordinary bank-reuse or odd-chunk defect found at 5–32 rows. |
| Default buffer dimensions | No further overrun found in activation planes, MoE slots, logits, attention partials or the default Split-K schedule. I checked attention chunk bounds for every legal base position and row count 1–32. |
| Wave reductions | No lane-permutation or reduction-tree defect found in `ops/kernels/vj_wave_reduce.hiph`. |

**Important qualification:** fast prefill and decode are not numerically identical implementations. In particular, prefill RS+AG rounds the reduced sum to FP16 again (`vj_m5n_ar_prefill.hip:453–471`), and the activation quantization and accumulation trees differ. Correct cache hand-over therefore does not imply identical generated IDs across chunk sizes.

# Part B — Claims

All decode rates below use `(len(ids) − 1) × 1000 / decode_ms`, as required by `INTERFACES.md:123`. The first generated token belongs to prefill.

## 1. Raw decode 207–210 tok/s

**Verdict: SUPPORTED for short contexts; OVERSTATED if applied to long contexts or the final merged build.**

| Log | Matched raw prompts | Range, tok/s | Pooled tok/s |
|---|---:|---:|---:|
| `full29.log:444–1764` | 9 × 160 tokens | 208.26–209.31 | 208.92 |
| `fresh32.log:207–1232` | 6 × 200 tokens | 207.60–208.08 | 207.83 |
| `needle.log:357–972` | 4 × 200 tokens | 207.30–207.61 | 207.43 |

The two additional `full29.log` speed runs reach 210.23 and 210.34 tok/s.

Long-context performance is materially lower:

- 2,260–2,600-token contexts: approximately **187 tok/s**.
- 5,064-token context: **183.63 tok/s**.

The launch scripts identify the real GGUF, three devices and builds v30/v32. These are measurements of **m5n/wins**, not performance measurements of commit `c74d7e4`.

## 2. MTP text equality and speed

**Verdict: SUPPORTED for the measured gated configurations.**

I compared the complete generated token arrays, not decoded text samples.

| Log | MTP/raw comparisons | ID mismatches |
|---|---:|---:|
| `full29.log` | 36 | 0 |
| `fresh32.log` | 18 | 0 |
| `needle.log` | 12 | 0 |
| **Total** | **66** | **0** |

Recomputed speed ratios:

| Workload | DraftGate | Fixed k=1 | Fixed k=3 |
|---|---:|---:|---:|
| Finished-answer prompts | 0.9647–1.0733× | 0.9784–1.0515× | 0.7561–0.9537× |
| Thinking prompts | 0.9995–1.0933× | 0.9940–1.0570× | 0.8123–0.9408× |

The claimed rounded ranges are accurate. Mean gated speedups were **1.022×** and **1.040×**, respectively.

The logged gate runs also exercised 478 draft-but-drop decisions across the three files.

Qualifications:

- All used the full 262,144-token draft vocabulary, not the executable's default 32,768 shortlist.
- The answer prompts close thinking explicitly. The thinking runs begin with `[THINK]`, but two leave thinking before token 200.
- The benchmark intentionally continues past EOS.
- These results establish parity on the tested inputs, not universal parity or parity of the new wide-prefill implementation.

## 3. “2× MTP is out of reach with this draft head”

**Verdict: SUPPORTED as a conditional engineering forecast; OVERSTATED as a general impossibility result.**

`mtpceil.py:6–21` reproduces the stated estimates.

| Workload | Perfect foresight, free drafts | Foresight, 0.76 ms/draft |
|---|---:|---:|
| Thinking prompts, mean | 1.58× | 1.28× |
| Answer prompts, mean | 1.57× | 1.27× |

Individual free-draft estimates range from **1.479× to 1.660×**.

I also reconstructed the actual accepted-prefix histogram from `k_hist` and `hit`, eliminating the script's small end-of-generation approximation. The overall means become **1.572×** and **1.274×**. The conclusion is unchanged.

**Input checks:**

- `full29.log:264–273` gives 4.540, **6.471**, 7.699 and 8.821 ms per prompt step.
- The script's 6.25 ms comes from `neonmtp/work/tree_dev1.log:3`: 525.091 ms divided by 84 chunks.
- These are principally prompt-step proxies for verification, rather than isolated full verification measurements including every output-head operation.
- The 0.76 ms draft cost is an approximation, not a directly established universal constant. The separate full-head measurement in `tree_dev1.log:17` is 145.363/255 = **0.570 ms per draft** with that implementation.

The model is deliberately optimistic. It already misses 2× with free drafts.

However, its acceptance distribution comes from fixed-depth-three runs at their observed step boundaries. It does not bound different step boundaries, different workloads, improved draft heads, substantially cheaper verification, or alternative execution strategies. Even at the assumed costs, perfect acceptance would yield approximately **2.18×** with free drafts.

The defensible statement is: **2× is not credible for these sampled workloads, this depth-three acceptance distribution and these verification costs.**

## 4. Hidden fact found at 564–5,064 prompt tokens

**Verdict: SUPPORTED.**

I decoded both the input IDs in `needle.jsonl:1–6` and the generated IDs in `needle.log:31,56,81,106,131,156`.

| Prompt tokens | Correct answer before EOS |
|---:|:---:|
| 564 | Yes |
| 1,465 | Yes |
| 1,965 | Yes |
| 2,265 | Yes |
| 2,564 | Yes |
| 5,064 | Yes |

Each prompt contains one occurrence of the requested maintenance code. Every answer begins with **`copper-lantern-42</s>`**.

This is six successful retrievals, including three beyond the sparse switch. It is not a general long-context evaluation: the fact, question and approximate insertion depth are shared, and every run used **chunk 4**, not chunk 32.

## 5. Accuracy against CPU reference

**Verdict: SUPPORTED for high final-state agreement; WRONG if claimed to pass the strict 0.998 all-tap criterion.**

Recomputed with `cmpn.py par40/ref real40_v30 25`, supplemented by per-row cosine and router-set comparisons.

| Metric | v30 | Unmerged control |
|---|---:|---:|
| Comparable numerical taps | 242 | 242 |
| Taps below 0.998 | **62** | 70 |
| Worst cosine | 0.980968 | 0.979371 |
| Minimum final cosine | 0.998070 | 0.997975 |
| Median final cosine | 0.999852 | 0.999808 |
| Router pick overlap | 98.81% | 99.01% |

Further evidence:

- Worst tap: `b18.moe_latent_sum.npy`, row 21.
- Second worst: `b18.ffn_out.npy`, 0.983214.
- Router overlap: **6,917/7,000**, or 83 differing picks.
- All four generated IDs match `par40/oracle.log:4–8`: `[34,1073,2731,14852]`.
- All 270 common dump arrays are identical between `real40_v30` and `real40_v30x4`.

The CPU reference contains another 64 GDP convolution/state arrays absent from the GPU dump. `cmpn.py:3–5` silently skips missing files. The 270 comparable arrays consist of 242 numerical taps and 28 router-ID arrays.

v30 improves the numerical-tap count and final cosine relative to the control, though router agreement is slightly worse. This comparison does not certify the newly merged prefill kernels.

---

The benchmark claims are mostly sound within their actual scope. The blocking findings are the stale-tag counterexample and the missing Split-K dependency barrier. Neither is disproved by the historical successful runs.

VERDICT: FAIL
