# Ornith decode: attention geometry sweep and ms/token breakdown (2026-11-15, d40a54)

Build `49b221852ea7967b17398dfa1bbb939cb9f00198970b42b6434299541129a704` (tiled ordered GQA:
Group/Tile/Parts are template parameters, `STRATA_Q36_GQA_GROUP` / `STRATA_Q36_GQA_TILE` select them).

## Geometry sweep at 23.8K, MTP off, greedy, 128 tokens

| arm | LDS | blocks/CU | decode t/s | ms/token | vs base |
|---|---:|---:|---:|---:|---:|
| base (`k_attn_part`, 32 blocks/chunk) | - | - | 23.8 | 42.0 | - |
| **g16t16** (`part<16,16,1>`) | 60,416 B | 1 | **31.1** | **32.2** | **+30.7%** |
| g8t8 (`part<8,8,2>`) | 31,744 B | 2 | 24.4 | 41.0 | +2.5% |
| g4t8 | 23,552 B | 2 | not measured (run interrupted) | - | - |

g16t16 also reproduced the base greedy ids exactly (128/128) and at 8K gave 36.9 vs 36.0 t/s.
g8t8 was parity-clean but slower: splitting 16 heads into two blocks doubles the K/V chunk reads, and the
extra residency does not pay for it. The 16-head/60 KiB kernel wins despite one block per CU.

## Decode breakdown at 22K (rocprofv3 per-launch trace, 64 tokens)

| component | ms/token | share of decode |
|---|---:|---:|
| `q36_ordered::part<16,16>` | 7.236 | 23.8% |
| `k_attn_merge` | 0.484 | 1.6% |
| rest of decode (experts, GDN, GEMMs) | 22.71 | 74.6% |
| **decode wall** | **30.43** | 100% |

Attention launches: 768 = 64 tokens x 12 attention layers; 256 blocks per layer (128 chunks x 2 KV heads),
256 threads, 60,416 B LDS.

## What this bounds

Eliminating attention entirely would leave **23.2 ms/token = 43 t/s** at this depth. Therefore:
- 40 t/s (25.0 ms) requires removing ~5.4 of the remaining 7.2 ms of attention.
- 50 t/s (20.0 ms) is unreachable by attention work alone; it also requires cutting the 23.2 ms body.

## Next bottleneck

Attention is now 7.2 ms/token and the body is 23.2 ms/token. The body — expert execution
(`native_gu_lds_kernel`, `native_down_multi`, `mul_mat_q`) plus `k_gdn_seq_cols` — is the larger target and
was not yet attacked for decode specifically (the earlier profile was 98% prefill and therefore misleading).

## Rollback

Baseline binary `$HOME/Desktop/strata-tp-work/src/ornith-q36-2gpu/scratch-build/strata` untouched.
Source backups: `run/attention_ordered.cuh.bak-*`, `run/q36_engine.cu.bak-tiled-*`.

## Configured context and graph buckets (run 20261115T1427Z-d40a54-ornith-buckets)

All arms g16t16, MTP off, 23.8K prompt, 128 greedy tokens.

| arm | configured ctx | decode t/s | ms/token | parity |
|---|---:|---:|---:|---|
| ctx32k | 32,768 | 31.1 | 32.2 | reference |
| ctx262k | 262,144 | 31.0 | 32.3 | 128/128 |
| ctx262k_buckets | 262,144 + buckets | 30.8 | 32.5 | 128/128 |

Two measured negatives:
1. **The full 262144 configured context costs nothing in decode** (31.0 vs 31.1). The chunks past the
   occupied prefix return immediately, so scheduling 1024 chunks instead of 86 is not a bottleneck.
2. **Attention graph buckets give no gain** (30.8 vs 31.0, inside run-to-run noise). Do not enable them for
   decode; they address launch work that is already free.

## Conclusion: the body, not attention, is now the target

At 22K the decode budget is 30.43 ms/token: attention 7.24 ms (23.8%), body 23.19 ms (76.2%).
The body is context-independent (the 2K baseline is 24.75 ms/token, of which attention is a fraction).

To reach 40 t/s (25.0 ms/token):
- attention alone would have to fall 7.24 -> 1.8 ms, a 4x kernel improvement; or
- the body would have to fall 23.19 -> 17.8 ms, a 23% cut, which is the more tractable path.

Eliminating attention entirely caps decode at ~43 t/s at this depth, so 50 t/s requires both.

## Decode-only body profile (same trace, last 1947.2 ms = the 64-token decode)

Total GPU busy 29.71 ms/token.

| kernel | ms/token | share | launches/token |
|---|---:|---:|---:|
| `q36_ordered::part<16,16,1>` | 6.74 | 22.7% | 11.8 |
| `native_mmvq` (expert GEMV) | 6.10 | 20.5% | **295** |
| `native_down` (expert down proj) | 3.60 | 12.1% | 47 |
| `native_gu_lds_kernel` | 3.18 | 10.7% | 47 |
| `k_moe_out` | 2.54 | 8.5% | 47 |
| `k_gdn_seq` | 1.37 | 4.6% | 35 |
| `k_add_rms_q` | 1.16 | 3.9% | 47 |
| `native_mmvq` (second variant) | 1.09 | 3.7% | 1.0 |
| `k_route_group` | 0.83 | 2.8% | 47 |
| `k_gemv_f32` | 0.78 | 2.6% | 47 |
| `k_gdn_ab` | 0.52 | 1.8% | 35 |
| `k_attn_merge` | 0.48 | 1.6% | 11.8 |
| `native_quantize_*` | 0.40 | 1.4% | 95 |
| `swiglu_entries_k` | 0.20 | 0.7% | 47 |

Grouped: **MoE expert path 17.94 ms/token (60.4%)**, attention 7.22 ms (24.3%), GDN 1.89 ms (6.4%),
norms/other 1.94 ms (6.5%).

## Next bottleneck: the MoE expert path, not attention

`native_mmvq` runs 295 times per token (6.10 ms) and `native_down` 47 times (3.60 ms). At 8 routed experts
per layer over 48 layers the expert GEMVs are effectively launched near-serially, so per-launch overhead and
lost batching dominate. Cutting this path by 26% reaches 40 t/s (25.0 ms) without touching attention at all.

Attention would need a 4x kernel improvement to reach 40 t/s on its own, which the geometry sweep shows is
not available (g8t8 with 2 blocks/CU was slower, and buckets gave nothing).

## native_mmvq deep profile (decode window of the same trace)

| kernel | launches/token | mean | median | max | grid Y | total ms/token |
|---|---:|---:|---:|---:|---:|---:|
| `native_mmvq` | **296** | 24.26 us | 7.68 us | 1156 us | **1** | 7.19 |
| `native_down` | 47 | 76.23 us | 76.16 us | 91.7 us | **8** | 3.60 |
| `native_gu_lds_kernel` | 47 | 67.38 us | 67.36 us | 83.2 us | **8** | 3.18 |

Structural finding: `native_down` and `native_gu_lds_kernel` already batch all 8 routed experts into one launch
per layer (grid Y=8, 47 launches/token = one per layer). `native_mmvq` does **not** — it fires ~6 separate
Y=1 launches per layer, 296 per token, with a median of 7.68 us against a mean of 24.26 us. The heavy tail and
the launch count are the signature of serialized per-expert dispatch, not of weight-read bandwidth
(one expert FFN slice is ~3 MB, ~4.3 us at 700 GB/s, which the 7.68 us median already brackets).

Highest-value next change: batch the mmvq expert products the way `down`/`gu` already are, so the per-token
launch count falls from ~296 toward ~48. Expected scale of the win: matching `native_down`'s per-launch cost
would take 7.19 ms toward ~3.6 ms, i.e. roughly the 7.2 ms/token that 40 t/s requires. This is a hypothesis
until measured.

## Harness reliability defect (must fix before further sweeps)

Three multi-arm sweeps hung on a non-first arm after "warmed up": the engine stayed alive with the GPU at
100% and never emitted a prompt line (observed 18+ minutes past a 2-minute prefill). Each time the run had to
be killed by hand and the arm's number was lost. Multi-arm scripts need a per-arm wall-clock bound and an
explicit FAILED record, so a hung arm cannot silently consume the window.

## Reconciliation of profiler totals (requested)

**Depth mismatch, not missing time.** The 32.15 ms/token figure is the 23.8K run; the profile is at 22K.
At 22K the decode window is 1947.2 ms for 64 tokens = 30.43 ms/token wall, of which GPU busy is 1901.4 ms =
29.71 ms/token. The real gap is **0.715 ms/token (2.4%)** — launch gaps and inter-stage synchronisation.
Comparing a 22K profile against a 23.8K measurement accounts for the apparent ~3.16 ms.

**Why native_mmvq's mean is 3x its median.** The distribution is bimodal, not noisy:

| percentile | duration |
|---|---:|
| p50 | 7.68 us |
| p90 | 41.6 us |
| p99 | 78.4 us |
| max | 1156.16 us |

The top 1% of launches (190 of 18,963) hold **17.5%** of the total time. Two different products are being
dispatched through the same kernel — a fast mode consistent with one expert FFN slice's weight-read bound
(~3 MB at 700 GB/s = 4.3 us) and a slow mode 5-10x that.

**Where the launches come from.** `Engine::mmq()` batches *tokens* (`for c0 in 0..T step 8`), not experts.
For decode T=1 it emits exactly one launch per matrix, so 296 launches/token means ~6 matrices per layer are
being dispatched individually. By contrast `native_down` and `native_gu_lds_kernel` already batch the 8
routed experts into one launch per layer with grid Y=8.

## Harness fix (implemented)

`bench-arm.sh` runs each arm with `timeout -k 15 $ARM_TIMEOUT setsid flock ...`, so the timeout kills the
engine's whole process group rather than the flock wrapper (the previous root cause: `timeout 900 flock ...
"$B"` signalled flock, leaving the engine alive at 100% GPU and starving every later arm). It also refuses to
start on a busy GPU, cleans up the engine after every arm, and always writes a row — `FAILED(reason,rc,secs)`
on timeout/OOM/no-result — so an arm can no longer vanish from the table.

## Shared-expert fusion attempt: parity-clean, speed-neutral (negative)

`shared_gu()` has a fused gate+up+swiglu+q8 kernel (`k_sh_gu`) that replaces three launches with one and is
documented as bitwise the separate calls. It was gated on `a.n_in / 32 <= 64` (n_in <= 2048); this model's
hidden size is 3072, so `nb = 96` and the fused path was rejected on every layer.

Relaxed the guard to `<= 128` (the kernel takes `nb` as a runtime parameter, so 96 is in range), rebuilt
(`7dac1576c9ad6a2e50078a4badefae1a18cb896d89441c68b6452faff7dc2661`), and measured at 23.8K, MTP off:

| build | decode | ms/token | parity |
|---|---:|---:|---|
| g16t16, guard 64 | 31.1 | 32.2 | 128/128 |
| g16t16, guard relaxed to 128 | 31.0 | 32.3 | 128/128 |

**No gain, output identical.** Either the guard was not the binding condition (another predicate in
`shared_gu` still rejects this shape) or the fused kernel is speed-neutral here. The change is safe but
pointless; do not adopt it without a profile showing `k_sh_gu` actually engaging.

## Where the 296 native_mmvq launches come from (corrected)

The routed experts are NOT the source: `native_gu_lds_kernel` and `native_down` already batch all 8 experts
with grid Y=8, one launch per layer. The 296 launches are the **dense per-layer matrices** — qkv + wo (12
attention layers), qkv + zg + ssm_out (36 GDN layers), sh_gate + sh_up + sh_down (48 layers). `Engine::mmq()`
batches *tokens* (`for c0 in 0..T step 8`), so at T=1 it emits exactly one launch per matrix.

Batching these is a different problem from batching experts: they have different shapes and different inputs,
so the grid-Y=experts pattern does not transfer. The candidates are (a) pair-fusing same-shape matrices on one
input (sh_gate/sh_up, and qkv's three projections), and (b) reducing the launch count by fusing the GDN
layer's three products.

## Harness note

Per `skill://decode-kernel-attribution`: `Grid_Size_X` in the trace is work-items (`blocks x workgroup`), not
blocks; a mean much greater than the median means two products share one kernel; and a large gap between a
profile and an end-to-end number is usually a depth mismatch, not lost time.

## GEMV wave-kernel audit and multi-row implementation

`native_mmvq_wave_kernel<F, NCOLS, R>` already had R as a template parameter, but `wave_launch_n` hardcoded
`constexpr int R = 1` — one output row per 64-lane wavefront, so 4 rows per 256-thread block. The reduction is
a full 64-lane butterfly per row, so R only changes how many independent weight streams one wavefront
carries; the quantized activation x (~3.3 KB at n_in=3072) is shared by every row and stays cache-resident.

Implemented: `R` promoted to a template parameter with a default of 1, plus `STRATA_MMVQ_ROWS` (1/2/4)
selecting the instantiation for `ncols == 1` (decode). Other column counts keep R=1, so the template count
stays at 16 + 2. Build `9b3448303b6878493dc10490a7ed008a967262e0c057e689d90cf436c735f03d`.

### Measured

| arm | decode | prefill | parity |
|---|---:|---:|---|
| g16t16, R=1 (reference) | **31.1 t/s** | 181.2 t/s | 128/128 |
| g16t16, R=2 | 28.3 t/s | **147.6 t/s** | 128/128 |
| g16t16, R=4 | not measured | - | - |

**The R=2 number is confounded and must not be read as a regression.** Its prefill was 147.6 t/s against the
181.2 t/s reference — the machine was ~18% degraded during that run, while decode was only 9% lower. R=2 is
parity-clean; a clean re-measurement is required before any conclusion.

### Harness status (blocking reliable measurement)

Repeated runs hang in **prefill** (engine alive, log frozen at "warmed up", 10+ minutes past a 2-minute
prefill). Prefill does not use `mmvq` at all (T=1024 > kGemmT=8 takes the GEMM path), so this is not caused by
the kernel changes. It has now blocked or corrupted six measurement attempts this session and is the single
biggest obstacle to progress; it must be diagnosed (graph capture? pipelined-window handoff? guard service?)
before further sweeps are worth running.

## Per-projection decode profile: bandwidth vs latency (the decisive result)

Derived from the existing 22K trace without a new GPU run. For `native_mmvq_wave_kernel` with R=1,
`blocks = ceil(n_out/4)` and `Grid_Size_X = blocks * 256`, so n_out is recoverable per launch. Weight bytes at
Q8_0 = 1.0625 B/weight.

| n_out | launches/tok | mean | ms/tok | matrix | MB read | GB/s | verdict |
|---:|---:|---:|---:|---|---:|---:|---|
| 3072 | 94.5 | 21.18 us | 2.00 | ssm_out / wo / sh_down | 26.7 / 3.3 | 1262 / 158 | mixed |
| 12288 | 35.4 | 44.08 us | 1.56 | GDN qkv | 40.1 | 910 | roofline |
| 8192 | 35.4 | 30.81 us | 1.09 | zg | 26.7 | 868 | roofline |
| 248320 | 1.0 | 1106.19 us | 1.09 | **LM head** | **810.5** | **733** | roofline |
| 16384 | 11.8 | 56.46 us | 0.67 | attention qkv | 53.5 | 947 | roofline |
| 1024 | 94.5 | 6.83 us | 0.65 | sh_gate / sh_up | 3.3 | 489 | **latency** |
| 512 | 23.6 | 5.51 us | 0.13 | small | 1.7 | 303 | **latency** |

MI50 HBM2 peak ~1024 GB/s; realistic sustained 700-800 GB/s.

### Consequences

1. **The large projections are already at the memory roofline (733-1262 GB/s).** Weight repacking and Wave64
   geometry changes cannot speed them up: there are no wasted bytes to recover. The only lever is reading
   FEWER bytes.
2. **The LM head is 1.09 ms/token reading 810 MB at 733 GB/s** — 15% of all mmvq time in one launch, purely
   bandwidth. Q6_K packing (6.5625 vs 8.5 bits/weight) would cut it to ~626 MB, saving ~0.24 ms/token.
3. **Only the latency-bound set has headroom**: sh_gate/sh_up (489), sh_down (158), small (303) — about
   2.8 ms/token of the 7.19 ms. This is where R=2/R=4, 32-lane subgroups and register blocking belong, and
   they should be shape-gated to these matrices rather than applied globally.

### Why 40 t/s is out of reach at 23.8K without MTP

```
decode now                              32.15 ms   31.1 t/s
- all latency-bound mmvq (best case)    -2.80     29.35 ms = 34.0 t/s
- attention halved                      -3.60     25.75 ms = 38.8 t/s
both                                               ~38 t/s
target 40 t/s                            25.00 ms
```

Even zeroing every latency-bound GEMV and halving attention lands near 38 t/s. The remaining time is in
bandwidth-saturated work, so reaching 40 t/s requires fewer bytes per token (lower-bit weights for the LM head
and the large projections) — a quantization decision, not a kernel one.

## CORRECTION (2026-11-15, after reading real GGUF tensor metadata)

**The bandwidth table above is wrong and is superseded by this section.** It assumed Q8_0 (8.5 bits/weight)
for the dense matrices. The GGUF says they are **Q4_K (type 12, 4.5 bits/weight)**, so every MB figure was
~2x too high and every GB/s figure ~2x too high. The LM head is **Q6_K (type 14, 6.5625 bpw)**, not Q8_0 —
so the earlier "Q6 packing would save 0.24 ms" suggestion was moot; it is already Q6_K.

Real shapes and types read from `Ornith-122B-AD-D4.gguf` (899 tensors):

| matrix | layers | n_in x n_out | type | bpw | MB/layer | us | GB/s |
|---|---:|---|---:|---:|---:|---:|---:|
| attn_qkv | 36 | 3072x12288 | Q4_K | 4.50 | 21.23 | 44.08 | 482 |
| attn_gate | 36 | 3072x8192 | Q4_K | 4.50 | 14.16 | 30.81 | 460 |
| ssm_out | 36 | 8192x3072 | Q4_K | 4.50 | 14.16 | 21.18 | 669 |
| attn_output | 13 | 8192x3072 | Q4_K | 4.50 | 14.16 | 21.18 | 669 |
| attn_q | 13 | 3072x16384 | Q4_K | 4.50 | 28.31 | 56.46 | 501 |
| output (LM head) | 1 | 3072x248320 | Q6_K | 6.56 | 625.77 | 1106.19 | 566 |
| ffn_gate_shexp | 49 | 3072x1024 | Q4_K | 4.50 | 1.77 | 6.83 | 259 |
| ffn_up_shexp | 49 | 3072x1024 | Q4_K | 4.50 | 1.77 | 6.83 | 259 |
| ffn_down_shexp | 49 | 1024x3072 | Q4_K | 4.50 | 1.77 | 21.18 | 84 |
| attn_k / attn_v | 13 | 3072x512 | Q4_K | 4.50 | 0.88 | 5.51 | 160 |

### Retraction

The earlier claim "the large projections are already at the memory roofline (733-1262 GB/s); only reading
fewer bytes helps" is **withdrawn**. With the correct byte counts nothing exceeds ~670 GB/s against a
~800 GB/s achievable ceiling. There is 1.2-1.7x headroom on the large matrices and 3-9x on the small ones,
so kernel-level work on this path is justified.

### Revised upside

Bytes per token through `native_mmvq`: ~3.18 GB. At 800 GB/s that is ~3.98 ms/token against the measured
7.19 ms, i.e. **~3.2 ms/token recoverable**. Decode would go 32.15 -> ~28.9 ms (**~34.6 t/s**), still short
of 40 t/s but a real gain, and it changes the ranking: GEMV work now precedes attention work.

### Method note

Bandwidth is `MB_per_layer / mean_us` from the per-launch trace, with `n_out` recovered from
`Grid_Size_X / 256 * 4` (R=1) and `n_in`/type read from the GGUF tensor table. Where several matrices share an
`n_out` (the 3072 group mixes ssm_out, attn_output and ffn_down_shexp) the per-matrix GB/s is an average over
that mix, not a per-launch measurement.
