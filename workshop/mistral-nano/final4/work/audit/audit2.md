# Independent audit — round 2

Reviewed `m5n/final-w4` at `a3ae63b` and `m5n/gatefix` at `32e599c`. Source review, existing gfx906 code-object inspection, CPU emulation, exhaustive row-count arithmetic and independent log recomputation. No GPU or engine execution. Source trees unchanged.

Paths below are relative to the respective source trees; log paths are relative to `/srv/dev-bulk/builds/m5n`.

## Part A — Findings

### P0-1 — Dormant exchange flags can still accept stale payloads

**Confidence: High. Counterexample established; corruption depends on timing.**

- `ops/kernels/m5n/vj_m5n_ar_prefill.hip:58–63,493–522`
- `tools/m5n/vj_m5n_engine.cpp:256,1173–1175,1207–1209,1339–1342`
- `tools/m5n/m5n_hsa.hpp:209–212`

This is distinct from round 1's tagged-cell defect. It is an inherited vulnerability in the flag-based protocol, still present in Wave 4.

The receiver accepts `int32_t(seen - target_seq) >= 0`. This is safe only while an individual flag cannot fall more than half the sequence space behind.

The full model advances `seq_p` by 144 per wide forward. Consider:

1. Execute 14,913,081 five-row forwards, including any warm-up, without using larger prefill chunks.
2. Flags for token 5 remain zero.
3. Submit six rows. The first RS+AG sequence is `0x80000011`.
4. The untouched flag passes the comparison: `int32_t(0 - 0x80000011) = 2147483631`.

The owner can consume an unwritten peer payload. I confirmed the signed comparison in the existing `w1` code object.

This requires a very long process lifetime, not an ordinary prompt. The analogous exposure exists in the non-cell decode exchange at `vj_m5n_ar.hiph:95–100` when its flags remain dormant while tagged exchanges advance `seq`.

Neither supplied benchmark approaches this limit.

### P1-1 — `join()` still does not guarantee drain before exit

**Confidence: High.**

- `tools/m5n/vj_m5n_engine.cpp:1119–1131`
- `tools/m5n/m5n_hsa.hpp:25–28,358–364`

The additional five-second recheck fixes the specific omission identified in round 1. It does **not** establish the promised safety property.

If a rank remains live after that recheck, the code explicitly records `"still running"`, reads the status words and calls `die()`, which executes `std::exit(1)`.

A peer-writing queue can therefore remain active at process exit. The second check improves diagnostics and recovery time but does not guarantee safe teardown.

### P1-2 — `finals` is not reliably a prompt-only output

**Confidence: High.**

- `tools/m5n/vj_m5n_engine.cpp:270–276,1652–1666,1698–1715,1786–1798,2020–2037,2082–2085`

The intended scoring case — fresh file, `spec=off`, `max_new=1`, no probe — is correctly wired.

Other accepted configurations silently change the file contents:

- `spec=mtp,draft_test=1` writes the reference prompt and the measured prompt, even with `max_new=1`.
- Speculative verification appends all verified rows before rollback, including rejected drafts.
- `dump` enables a decode path that appends generated rows; ordinary raw decode bypasses the writer.
- `--mtp-probe` appends another prefill.
- Reusing an existing filename retains previous contents because the file is opened in append mode.

Consequently, identical prompt lengths need not produce identical file lengths. The supplied scoring requests avoid these cases, and `final4/work/nll.cpp:12` checks row count.

The writer should be scoped to the measured prompt rather than every `forward()`.

### P2-1 — GDP's 16-lane reduction is not bit-uniform across its row

**Confidence: High for the arithmetic difference; low that it explains substantial accuracy loss.**

`ops/kernels/m5n/vj_m5n_gdp_prefill.hip:63–68,582–590`

The two rotations cover all sixteen lanes, but different quads receive different floating-point addition trees. Unlike an XOR butterfly, the operation does not guarantee identical rounded sums across the row.

CPU counterexample: four quad sums `[1, -1, 2^-26, 0]`. The implementation produces alternating quad results of `0` and `2^-26`.

This matters because every lane uses its own `pred` to update its state columns. It is a rounding inconsistency, not a dropped lane or incorrect row mapping. The existing code object contains the stated rotations.

### P2-2 — Gatefix retains duplicate LDS writes

**Confidence: High; inherited, not a demonstrated bit-identity regression.**

`gatefix/src/ops/kernels/m5n/vj_m5n_moe_body.hiph:119–125,131–139,383–395`

With `nchunk=1`, hidden widths 1,376 and 1,344 require 86 and 84 `uint4` activation loads. The loop advances by 64 despite workgroups of 256 or 1,024 threads.

For example, threads 0 and 64 both write LDS element 64. The values come from the same source address, and the original implementation does the same thing. This is redundant conflicting access, not evidence that the rewrite changes results.

## Round 1 disposition

| Finding | Verdict |
|---|---|
| P0-1 — tagged-cell counters | **Fixed.** `vj_m5n_engine.cpp:833–841,850,959–960,1690–1695`: advancement now matches cell use; discarded ahead-recordings restore counters. |
| P0-2 — Split-K scratch dependency | **Fixed.** `vj_m5n_engine.cpp:676–689`: both split product and reduction dispatches have barriers. The merge retains the fix. |
| P1-2 — `join()` | **Partially fixed.** Rechecks all ranks, but can still exit with a live queue. |
| P1-3 — GDP tile | **Fixed.** `vj_m5n_gdp_prefill.hip:420,521`: old stride 548 floats, new stride 528; both multiples of four floats. |

No new defect attributable to the counter, Split-K or alignment corrections was found.

Round 1's separate concerns about tagged 64-bit peer-write visibility, lane-local timeout handling and attention vector alignment remain unresolved; the reviewed fixes do not address them.

## Wave 4 kernel review

I checked every row count **5 through 32**, including odd tails, against the host dispatch arithmetic.

| Area | Assessment |
|---|---|
| Q8 GEMM | **Clean.** `vj_m5n_gemm_q8.hip:75–105,180–232,241–353`; engine `653–689`. The 128-thread mapping covers each valid output exactly once. Odd K-block tails and router planes are covered. |
| Split-K allocation | **Clean.** The maximum is 393,216 floats at M=32, exactly 1,572,864 bytes. `sk × N ≤ 12288`; all selected splits are nonempty. |
| Full-duplex RS+AG | **Clean for ordinary sequence lifetimes**, subject to P0-1. `vj_m5n_ar_prefill.hip:392–566`; engine `1172–1223`. The 384 threads cover 3,072 elements. M=5 uses four groups, M=6–7 six, M≥8 eight. Per-token flags match both phases. |
| Persistent MoE | **Clean.** `vj_m5n_moe_prefill.hip:297–390,392–425,537–579`; engine `1364–1411`. Push groups return without waiting. Remaining groups partition work by stride `300−min(M,8)`. Separate b2 and down launches use 300 groups. No missing or duplicated output tile found for either 42- or 43-tile expert widths. |
| GDP gates and recurrence | **Indexing and synchronization clean.** `vj_m5n_gdp_prefill.hip:332–412,519–619,623–662`; engine `1258–1264`. Two-token gate batches cover odd M; sixteen groups own four distinct rows each. State handoff and convolution-ring updates are consistent. Numerical qualification in P2-1. |

The MoE schedule does not require all 300 groups to be simultaneously resident for correctness. There is no inter-group work-queue wait or circular producer/consumer dependency.

## Gatefix — independent equivalence review

**No blocking regression found in the diff against `9175ba9`.**

I reran `tests/m5n_gate_emu/run.sh` using CPU-only scratch under the authorized audit directory.

| CPU comparison | Cases | Differing |
|---|---:|---:|
| GDP | 48 | 0 |
| FMV | 33 | 0 |
| GEMV | 84 | 0 |
| MoE | 71 | 0 |
| **Total** | **236** | **0** |

Source and existing compiled-object checks:

- `vj_m5n_gdp_stage.hiph:15–130`: same gate FMA order, convolution ordering, channel ownership and recurrence; no missing workgroup barrier.
- `vj_m5n_fmv.hiph:89–134` and `vj_gemv_q8_body.hiph:49–122,179–185,285–291`: opaque address operands preserve values. The new lane moves implement the original XOR partners.
- `vj_m5n_moe_body.hiph:189–324,406–435`: same block traversal, nibble decoding, scale bits and reduction order. The record base remains 64-bit; the within-record and partial-buffer offsets fit 32 bits.
- `vj_m5n_multi.hip:43–107` and `vj_m5n_overlap.hip:14–49`: no lost dependency found.

The seven targeted kernels report 47–48 VGPRs and zero scratch in `gatefix/work/g2.gate:61,76,78–79,81–82,93`. This is not a claim that every kernel in that build passes the strict gate.

The CPU emulator disables the GPU register-pinning macros. These results strongly support source equivalence but do not constitute a GPU bit-for-bit certification.

## Part B — Claims recomputed

### 1. Merged build speed and hidden-fact retrieval

**Verdict: SUPPORTED.**

`final4/work/job.sh:1–3` identifies the real weights, three-device launch and `w1` build. I matched the input requests and generated arrays to `real.jsonl` and `real.log`.

| Measurement | Recomputed tok/s | `real.log` lines |
|---|---:|---|
| Raw decode, four short prompts | 209.86–210.02 | 732,813,894,975 |
| Raw decode, pooled | **209.96** | Same |
| Prefill 512 | 1126.97, 1126.61 | 186,191 |
| Prefill 2048 | 1109.19 | 646 |
| Prefill 8000 | 1071.71 | 651 |

Decode uses `(len(ids)−1) × 1000 / decode_ms`. The profiled 512-token run is excluded.

**Hidden fact: 6/6 confirmed.** At lengths 564, 1465, 1965, 2265, 2564 and 5064, each prompt contains the fact once and each generated answer starts with `copper-lantern-42</s>` (`real.log:56,81,106,131,156,181`).

The 210 tok/s figure is for short contexts. The 5064-token retrieval decodes at 184.92 tok/s.

The measurements are of `w1`, not a separate timing of the `finals` change. All four reviewed prefill code objects are byte-identical between `w1` and `w2`.

### 2. Accuracy loss explained by different expert selections

**Verdict: PARTLY SUPPORTED. Similar frequency is correct; it does not establish comparable accuracy.**

Recomputed against `wins/work/par40/ref`, using only prompt rows 0–21. A different pick means a different unordered top-ten set.

| Metric | Decode v30 | Wave 2 | Wave 3 | Wave 4 |
|---|---:|---:|---:|---:|
| Different-set rows / 616 | 74 | 69 | 57 | 70 |
| Individual missing experts | 74 | 69 | 60 | 74 |
| Numerical tap-row cosines below 0.998 | 75 | 126 | 129 | **148** |
| Worst final cosine | 0.999280 | 0.996037 | 0.990919 | **0.989141** |
| Median final cosine | 0.999853 | 0.999809 | 0.999848 | 0.999833 |

The different-pick counts reproduce exactly. The worst Wave 4 errors do involve changed routing: `b37.ffn_out.npy`, row 20, reaches **0.957593**; `b37.moe_latent_sum.npy` reaches 0.968046.

But same-pick rows also degrade:

| MoE tap, same expert set | Decode failures below 0.998 | Wave 4 failures below 0.998 |
|---|---:|---:|
| `moe_latent_sum` | 1 | 5 |
| `ffn_out` | 3 | 9 |
| `mixer_out` | 1 | 6 |
| `mixer_in` | 7 | 12 |
| `streams` | 2 | 7 |

Examples where **both** builds match the CPU expert set:

| Tap, zero-based row | Decode | Wave 4 |
|---|---:|---:|
| `b36.moe_latent_sum.npy`, 20 | 0.999613 | 0.994646 |
| `b29.ffn_out.npy`, 20 | 0.999476 | 0.994122 |
| `b34.ffn_out.npy`, 20 | 0.999672 | 0.995041 |
| `b23.ffn_out.npy`, 21 | 0.998215 | 0.995400 |

Of Wave 4's 148 failures, **128 occur on rows 20 and 21**. Their final cosines are 0.989141 and 0.995789, compared with decode's 0.999529 and 0.999664.

Importantly, I found no below-threshold same-pick MoE tap before that token had experienced an earlier routing difference. Accumulated upstream error is therefore plausible. These dumps do not isolate an independent faulty MoE computation.

The defensible conclusion is that routing changes explain many large deviations, but Wave 4 also propagates larger errors through subsequent matching layers. Similar routing frequency is insufficient evidence of accuracy parity.

### 3. Synthetic chunk-size mismatches

**Verdict: 8/30 confirmed. Rounding is plausible; harmlessness is not established.**

First differing generated token, zero-based:

| Prompt length | Last chunk | Step | Logged margins, chunk 1 / 32 |
|---:|---:|---:|---:|
| 39 | 7 | 1 | .011 / .008 |
| 41 | 9 | 1 | .016 / .044 |
| 53 | 21 | 0 | .126 / .016 |
| 55 | 23 | 0 | .058 / .019 |
| 58 | 26 | 2 | .031 / .061 |
| 59 | 27 | 2 | .035 / .036 |
| 60 | 28 | 3 | .073 / .173 |
| 62 | 30 | 1 | .044 / .028 |

Source: `final4/work/smoke.log:49–54,69–74,188–193,208–213,240–245,250–255,261–266,279–284`.

There is a noticeable concentration: **6/12** tests with final-chunk sizes 21–32 differ, versus **2/18** below 21. It merits follow-up, although the split is post hoc and prompt content is not controlled.

The smaller logged margin at first divergence has median **0.0235**, versus **0.1675** for equal-token comparisons before divergence. The maximum smaller margin is 0.073. These are shard-winner margins, not true top-two margins (`vj_m5n_engine.cpp:1579–1593`).

Six mismatches first appear during later decode steps. There is no consistent odd/even, tile-boundary or incomplete-group failure, and the static coverage checks find none.

**Assessment:** numerical sensitivity is more likely than a row-count indexing bug. The concentration in larger tails and the real-weight accuracy regression prevent calling it proven harmless.

---

FINAL-W4: FAIL  
GATEFIX: PASS
