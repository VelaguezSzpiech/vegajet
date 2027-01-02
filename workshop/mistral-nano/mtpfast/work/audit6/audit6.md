# Independent audit — round 6, `c9c9581`

**No confirmed P0 remains. Two release blockers remain: inconsistent arithmetic in a supported speculative configuration and compiler qualification.**

The candidate differs from the tested build `1d3928d` only in `ops/kernels/hsaco_gates.txt`. Review and independent tests were CPU-only; no engine or GPU execution.

## Ranked findings

### P1-1 — Equal tuning does not guarantee equal arithmetic

**High confidence in the arithmetic difference; token divergence theoretical.**

`tools/m5n/vj_m5n_engine.cpp:255,753,893,980,1197–1199,1281–1287,2299–2300`

This accepted configuration remains problematic:

```json
{"spec":"mtp","fast_m":"0","merge":"1","merge_m":"0","tune":"7,4,4,4,4,1,1"}
```

- Raw M=1 uses merged kernels, one down chunk and FP16 exchange.
- Verification M=2–4 uses unmerged kernels, hardcoded four down chunks and FP32 exchange.

The new equality guard passes. Both the reduction tree and exchange precision differ. A sufficiently close prediction can therefore change the generated token.

This is an inherited defect outside the measured fast configuration. Reject mixed merged/unmerged speculative execution or establish equivalent arithmetic.

### P1-2 — Compiler qualification remains incomplete

**High confidence. Independently reproduced.**

`ops/kernels/hsaco_gates.txt:3–8,1145–1146,1178,1200,1219–1220`  
`ops/kernels/m5n/vj_m5n_ar.hiph:36,105`  
`ops/kernels/vj_m5n_gdp.hip:7,70`

The manifest covers all 108 distinct symbols in the 25 code objects. The generated gate table matches the candidate. **24/25 objects pass the manifest gate; all 25 pass the LDS ISA scanner.**

Remaining failures:

| Kernel or source | Finding |
|---|---|
| `vj_m5n_gdp_step` | 20 B private scratch, four VGPR spills |
| `vj_m5n_gdp_recur` | 82 VGPR, limit 64 |
| Legacy GDP kernels | Flat memory operations |
| `vj_m5n_moe_up` | Two flat memory operations |
| `vj_m5n_ar.hiph` | Two banned inline-assembly global loads |

These are compiler-policy failures, not demonstrated numerical failures.

Two draft-head classifications should be tightened:

| Kernel | Current | Recommended | Actual VGPR |
|---|---|---|---:|
| `vj_m5n_draft_1bit_screen` | tiled | stream | 34 |
| `vj_m5n_draft_rerank_q8` | tiled | stream | 17 |

Both perform standalone single-token vocabulary-weight products (`vj_m5n_draft_head.hip:85–146,149–185`). Neither currently exceeds 48; the incorrect classification weakens the future regression gate.

### P2-1 — The regression checker can falsely certify fast dispatch

**High confidence. Reproduced with modified log records in memory.**

`tests/m5n_fast_emu/requests.py:28–50`  
`tools/m5n/vj_m5n_engine.cpp:1896,2301–2311`

The checker trusts reported `fast_m`, tolerates missing verification counters and includes prompt-tail forwards in `fast_steps`.

It accepted all of these negative cases:

- Every fast flag and counter changed to zero.
- Only raw and old-verifier results retained.
- One fast forward removed from `p34-tail2/fast-k1`, concealed by its prompt-tail forward.

The actual supplied logs pass stronger independent checks. This is a regression-test weakness, not evidence that these runs fell back.

### P2-2 — Validation has two remaining edge cases

**High confidence.**

- `tools/m5n/m5n_request.hpp:14–16,69–73`: backslash skips the following byte without checking it. All 32 raw control characters immediately following a backslash still pass string parsing. Neither output-path validator accepts those strings, so the destructive NUL-path defect is closed. Malformed IDs can still corrupt result formatting.
- `tools/m5n/vj_m5n_engine.cpp:2288–2300`: invalid speculative settings are rejected after warm-up and exclusive creation of `finals`. A rejected request can leave an empty file that prevents retry.

## 1. Request parsing and output safety — PASS

**High confidence. Round 5 P0-1 closed.**

`tools/m5n/m5n_request.hpp:12–17,29–33,65–74`  
`tools/m5n/vj_m5n_engine.cpp:1993–1997,2217–2220,2293–2297`

Independent parser tests confirmed:

- All 32 unescaped control characters rejected in both output fields.
- Escaped top-level names rejected.
- Escaped output paths rejected, including the control-character edge case above.
- Existing dump directories, files and final-component symlinks fail `mkdir` before any tap is opened.

Compared old and new parser outputs, including every field and both path validators:

| Request directory | Lines | Rejected | Changed meaning |
|---|---:|---:|---:|
| `..` | 138 | 0 | 0 |
| `../acc` | 371 | 0 | 0 |
| `../../../final5/work` | 103 | 0 | 0 |
| `../../../final4/work` | 94 | 0 | 0 |
| **Total** | **706** | **0** | **0** |

The five `prompts.jsonl` lines are generator inputs, as before.

`../../../final5/work/real.jsonl:25` and `real2.jsonl:2` both specify the existing `got32` directory. They still parse identically but now intentionally refuse to overwrite it.

Path replacement between creation and opening remains a **theoretical concurrent-filesystem race**, not ordinary directory reuse.

## 2. Actual fast verification and sparse selection — PASS

**High confidence for the supplied runs.**

`tools/m5n/vj_m5n_engine.cpp:542,637–648,756–758,1071–1074,1140–1146,1240–1242,1896,2300–2301`

Direct inspection of `synth6b.gguf` found zero non-BF16-representable values in every populated router, blocks 3, 4, 5 and 40.

I matched requests against result records, recomputed verification counts, accounted separately for prompt tails and draft-test reference prefills, and compared every generated ID.

| Evidence | `../t4.log` | `../t4_64.log` |
|---|---:|---:|
| Results | 55 | 55 |
| Variants matching raw | 50/50 | 50/50 |
| Draft tests passing | 20/20 | 20/20 |
| Fast M=2 verifications | 1,245 | 1,245 |
| Fast M=3 verifications | 1,125 | 1,125 |
| Fast M=4 verifications | 1,840 | 1,840 |
| Fast prompt-tail forwards | 39 | 39 |
| Reported fast forwards | 4,249 | 4,249 |

Every counter reconciles exactly.

**Sparse selection confirmed.** `../synth4.sh:3` specifies top-k 64. Block 3 is attention (`core/m5n_model.hpp:32`). The 520-token prompt alone exercised 842 multi-row verifications entirely above the sparse threshold (`../t4_64.log:875–890`). All five raw sequences differ between ordinary and forced-sparse runs, supporting actual selection.

**Important qualification:** All ten synthetic gated cases per log used M=1 exclusively. Their fast counts, if nonzero, came from prompt tails. Fixed-depth tests establish synthetic fast verification.

### Real weights — `../long4.log` complete

All ten expected results are present. Both speculative variants match the corresponding raw sequence at every generated position.

| Prompt tokens | Gated fast verifies | K3 fast verifies | Matching IDs |
|---:|---:|---:|---:|
| 2,017 | 80 | 101 | 400/400 |
| 2,937 | 95 | 121 | 400/400 |
| 5,938 | 102 | 121 | 400/400 |

References: `../long4.log:216–219,420–423,624–627`.

**1,200/1,200 generated IDs matched**, including 620 actual multi-row verifications: 145 M=2, 85 M=3 and 390 M=4. Unlike the synthetic gated cases, real gated execution genuinely exercised fast verification.

Round 5's missing fast-path GPU evidence is resolved.

## 3. Unequal tuning guard — PASS narrowly; exactness remains conditional

**High confidence.**

`tools/m5n/vj_m5n_engine.cpp:2191–2197,2259–2271,2299,2322–2327`

The only engine call to `spec_decode` is downstream of the equality check. CLI requests, JSONL overrides, inherited tuning, draft tests, gated and fixed-depth decoding all pass through it.

Explicitly unequal `down` and `down_m` are refused. No bypass found.

However, P1-1 above demonstrates that equal configured values need not imply equal **effective** chunk counts.

## 4. Manifest and legacy GDP — PARTIAL FAIL

**High confidence.**

The four waiver ceilings match measured maxima: **62, 58, 62 and 67** respectively. `vj_m5n_gemv_set` uses 45 registers in `set.co` but 58 in `set4.co`; the shared symbol explains the stale-waiver warning on the former.

Apart from the two draft-head entries identified above, I found no clear misclassification. The generic MoE up/down kernels support runtime token tiles rather than being exclusively single-token streams (`vj_m5n_moe_body.hiph:345–419`), consistent with the manifest precedent at `hsaco_gates.txt:361–365`. The fused overlap and stage kernels are appropriately tiled.

**Default dispatch never launches a kernel from `vj_m5n_gdp.co`.**

- The object is loaded unconditionally (`vj_m5n_engine.cpp:357–360`).
- Rows 1–4 use merged stages by default (`:259,274,980,1240–1242`).
- Rows 5–32 use `vj_m5n_gdp_prefill.co` (`:1440–1443,1829`).
- Legacy GDP launches occur only after bypassing merged dispatch (`:1255–1261`).
- The spilling `gdp_step` symbol is not requested at all.

Therefore the failing legacy object is a packaging/qualification blocker, not evidence of default-path corruption.

## 5. Remaining release risks

**Engine and qualification work**

1. Reject mixed merged/unmerged speculative arithmetic. Otherwise a nondefault request can silently produce different greedy tokens.
2. Resolve or formally exclude failing legacy code objects, address strict-gate violations and correct the draft-head classes.
3. Strengthen regression checks to require expected variants and actual verification counts. Near-capacity GPU parity remains untested.

**Inherited hardware/driver assumptions — theoretical, not demonstrated engine failures**

- `ops/kernels/m5n/vj_m5n_ar.hiph:25–45`: correctness assumes an eight-byte peer cell cannot expose a fresh tag with stale payload. If that assumption fails, a wrong sum could be accepted silently.
- `tools/m5n/vj_m5n_engine.cpp:1295–1311`: exceptional timeout recovery depends on driver queue inactivation and teardown. A driver failure could leave a card requiring recovery.

The default fast greedy path now has credible short- and long-context evidence. The remaining release failure is not a failure of those measured results.

RELEASE: FAIL
