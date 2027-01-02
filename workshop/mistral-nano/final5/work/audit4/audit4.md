# Independent audit — round 4

**Candidate:** `8cceaa5`, `m5n/final-gate`, build `g4`.  
Read-only source review, CPU tests, gfx906 disassembly and independent loss recomputation. No GPU or engine execution. Source paths relative to `final5/src`.

## Ranked findings

### P0-1 — `finals` can still select the wrong output file

**High confidence. Reproduced using the candidate parser.**

`tools/m5n/m5n_request.hpp:10–15,29,54–59`  
`tools/m5n/vj_m5n_engine.cpp:1973–1978,2040–2044`

Round 3's specific field-name collision is fixed. However, the replacement parser recognizes escaped strings without decoding them and accepts non-string output destinations.

| JSON field | Actual filename selected |
|---|---|
| `"finals":"caf\u00e9.f32"` | Literal `caf\u00e9.f32`, not `café.f32` |
| `"finals":"a\"b"` | Literal `a\"b`, not `a"b` |
| `"finals":null` | `null` |
| `"finals":false` | `false` |

Escaped Unicode is ordinary output from Python's default JSON serializer. The wrong filename is deterministic. If it already exists, the engine truncates it.

This is an inherited parsing limitation with a destructive consequence, not another instance of the round 3 collision. Decode JSON strings properly and reject non-string destinations before opening files.

### P1-1 — The attention alignment fix does not work

**High confidence in the defect; theoretical numerical failure on this build.**

`ops/kernels/m5n/vj_m5n_attn_body.hiph:125,132,144,220,238–239`  
`ops/kernels/m5n/m5n_abi.hpp:79–81`

The candidate's gfx906 compiler reports:

```text
warning: not packing field 'v' as it is non-POD for the purposes of layout
```

Independent device compilation established:

- `sizeof(Uint4At4) == 16`
- `alignof(Uint4At4) == 16`, **not 4**
- Optimized LLVM IR still specifies `align 16` for the indexer and attention query copies.
- My compiled attention code object matches g4 byte-for-byte.

The 132-byte and 264-byte row strides still violate that alignment promise. Current instructions appear tolerant, but a compiler change could silently corrupt ordinary attention calculations.

Use a genuinely four-byte-aligned representation or copy from the byte pointer, and enforce the intended alignment with a device-side static assertion.

### P1-2 — Eight-byte peer-cell visibility remains unproven

**High confidence in the assumption; theoretical failure, unknown frequency.**

`ops/kernels/m5n/vj_m5n_ar.hiph:25–40`  
`ops/kernels/m5n/vj_m5n_glue_abi.hpp:33–39`

The receiver checks the upper tag, not the lower data word. A torn peer write could therefore pass validation with stale values. The hardware instructions are favorable, but still do not establish atomic visibility across the peer link.

No observed tear. A tear would be particularly troublesome because it need not set timeout status.

### P1-3 — Queue destruction is still not independently confirmed

**High confidence in the limitation; exceptional driver-failure risk.**

`tools/m5n/vj_m5n_engine.cpp:1120–1134`

The revised ordering is correct: request queue inactivation before reading status and check the returned code.

However, I reconfirmed that the installed ROCr `AqlQueue::Inactivate()` at `0xba590–0xba5be` discards the underlying destruction result and returns success.

A driver-level teardown failure could remain invisible. This is separate from the normal exchange-timeout behavior below.

### P2 — Remaining engineering and release-gate issues

- `tests/test_m5n_request.cpp:6–15`, `CMakeLists.txt:1436–1444`: standalone test passes but is not registered with CTest. Missing destination-type and decoded-escape tests.
- `ops/kernels/m5n/vj_m5n_moe_body.hiph:131–139,383–395`: duplicate same-value LDS writes remain. No demonstrated corruption.
- `tools/m5n/vj_m5n_engine.cpp:1940`: sequence-start test hook still accepts malformed numeric input.
- `ops/kernels/m5n/vj_m5n_multi.hip:56`, `ops/kernels/vj_m5n_gdp.hip:70`, `ops/kernels/hsaco_gates.txt:3–7,1121`: g4 metadata reports 67 VGPRs for `gemv_set_m_f32` and 82 for legacy `gdp_recur`. Resolve applicable compiler-gate exceptions separately. These are not demonstrated correctness failures.

## 1. Diff and request compatibility — FAIL

The original round 3 P0 reproductions now behave correctly:

- `id:"finals"` with an explicit destination selects that destination.
- `id:"finals"` without a destination selects nothing.
- Nested metadata does not supply top-level fields.

I compiled the old and new request-reading code independently and compared every request member, including token vectors and all optional settings.

| Work directory | JSONL files | Requests | Differences |
|---|---:|---:|---:|
| `final5/work` | 4 | 103 | 0 |
| `final4/work` | 4 | 94 | 0 |
| `wins/work` | 32 | 455 | 0 |
| **Total** | **40** | **652** | **0** |

The supplied parser test passed. The checked truncation operation and revised `join()` ordering are improvements.

All 21 g4 code objects are byte-identical to g3. My independent host build matches the g4 executable exactly.

**Verdict:** Historical compatibility passes. The original collision is fixed, but output-path handling and attention alignment remain defective.

## 2. Exchange timeout and caller isolation — PASS for g4

**High confidence, conditional on functioning hardware and memory transactions completing.**

`ops/kernels/m5n/vj_m5n_ar.hiph:31–40,95–113`  
`ops/kernels/m5n/vj_m5n_ar_mix.hip:18–32`  
`ops/kernels/m5n/vj_m5n_multi.hip:121–136`  
`ops/kernels/m5n/vj_m5n_overlap.hip:27–60`

I traced the compiled polling loops, EXEC masks, timeout stores, barriers and exits.

| g4 object | Cell timeout status-store addresses | Subsequent reduction barriers |
|---|---|---|
| `vj_m5n_ar_mix.co` | `0x1aa4`, `0x3040` | `0x2c50`, `0x3ffc` |
| `vj_m5n_multi.co` | `0x11f80`, `0x1346c` | `0x13020`, `0x14520` |
| `vj_m5n_overlap.co` | `0x2d6c`, `0x7db4` | `0x3d28`, `0x98d0` |

Each object contains eight compiled timeout comparisons with refreshed hardware timestamps. The hard limit is 50 million ticks; the sticky-status shortcut begins after 1,250 ticks.

The generated code stores failure status for timed-out lanes, restricts subsequent calculations to successful lanes, and allows completely unsuccessful waves to end. Remaining reductions can produce invalid intermediate values, but I found no indefinite software wait caused by this divergence on gfx906.

The relaxed atomic stores compile to ordinary aligned `global_store_dword` instructions, not read-modify-write instructions. That is sufficient for the sticky, single-value status protocol here.

**Host isolation:**

- `tools/m5n/m5n_hsa.hpp:340–343,358–363`: system-scope completion barrier and acquire wait.
- `tools/m5n/vj_m5n_engine.cpp:1115–1134`: every ordinary submission drains through `join()`, which terminates on any rank's nonzero status.
- `vj_m5n_engine.cpp:1655–1668,1711–1718`: hidden-state copies and raw-step result reads follow successful joins.

**No status-marked result reaches the caller through these paths.** Previously completed output rows can remain in a partial file if a later submission fails.

I would close round 3 P1-2 for these compiled objects. A wedged memory transaction or failed driver remains outside the software timeout guarantee. The source's divergent collective behavior also deserves reinspection after compiler changes.

## 3. Text quality — measurements PASS; general equivalence unproven

**High confidence in the measurements; limited statistical generalizability.**

`final4/work/nll.cpp:7–17`  
`final4/work/nll.jsonl:1–14`, `nll2.jsonl:1–3`

I independently recomputed all five paired comparisons using a numerically stabilized full-vocabulary softmax. I also verified the entire supplied FP32 head against the GGUF's dequantized Q8 output matrix.

The scoring alignment is correct: hidden row `r` predicts token `r+1`. The short texts therefore contribute 999 predictions each, and the long text contributes 2,999.

All four short `c1` and `c4` hidden-state files are **byte-identical**, not merely equal in rounded loss.

### Independent results

Loss in natural-log units per predicted token. Confidence intervals use 50,000 paired circular block-bootstrap samples with 32-token blocks, preserving local dependence within each text.

| Text | c4 loss | c32 loss | Difference | Approx. 95% CI |
|---|---:|---:|---:|---:|
| notes | 2.74719 | 2.74960 | +0.00241 | −0.00248 to +0.00737 |
| learn | 3.60489 | 3.60752 | +0.00263 | −0.00324 to +0.00835 |
| code | 0.29362 | 0.29871 | +0.00509 | −0.00173 to +0.01552 |
| doc | 1.63524 | 1.64133 | +0.00609 | −0.00081 to +0.01375 |
| long | 2.67098 | 2.67072 | −0.00026 | −0.00448 to +0.00395 |

All reported differences reproduce.

### Is the difference distinguishable from zero?

- **Individual texts:** None at the stated 32-token block length. Some borderline conclusions change with block length.
- **Four short texts pooled:** +0.00405, 95% CI **+0.00077 to +0.00772**. There is evidence of a small increase on these particular passages.
- **All 6,995 predictions pooled:** +0.00221, 95% CI **−0.00042 to +0.00495**, approximately `p=0.11`. Not distinguishable from zero at 5%.
- **Treating documents as independent units:** An exact two-sided paired sign-flip test gives `p=0.125`. Five documents are insufficient for a strong general claim.

The combined conclusion remains unchanged with 16-, 64-, 128- and 256-token bootstrap blocks.

The observed differences are small on average, but c32 changes **205 of 6,995 top-1 predictions**. Similar mean loss does not imply identical generation.

### Text selection and build comparison

Decoded inputs are project working instructions, optimization notes, Python argument-parser code, Perl diagnostics documentation, and a longer project/kernel handoff. They are genuine technical passages, but not a representative sample of general writing, conversation or multilingual use.

`final4/work/nll.sh:2`, `nll2.sh:2` confirm w3 and g4 respectively. Both independently rebuilt host executables match their supplied binaries.

- **Wide prompt kernels:** identical. All c32 chunks, including the final 8- and 24-row tails, use the same wide path.
- **Narrow prompt kernels:** not identical. Five objects changed: `attn_down`, `moe`, `multi`, `overlap`, `stage1`.
- The interrupted w3 `long_c4` file contains 1,256 rows. Every available byte matches the corresponding g4 prefix.

Dispatch references: `vj_m5n_engine.cpp:246,783,967–1055,1237–1419,1603–1668`.

**Verdict:** The numerical claim is accurate. The evidence supports a small, uncertain average quality difference, not a proof of equivalence or universal c1/c4 identity.

## Release decision

Fix output-path decoding and validation, and replace the ineffective attention alignment wrapper. Those are the immediate release issues. Separately resolve the compiler-gate exceptions and explicitly accept or eliminate the remaining peer-visibility and exceptional teardown risks.

The timeout divergence itself is not a demonstrated blocker on g4.

RELEASE: FAIL
