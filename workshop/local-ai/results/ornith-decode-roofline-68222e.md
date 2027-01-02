# Ornith-122B-AD-D4 decode: byte budget, roofline, and why the second MI50 does not speed decode up

Session 68222e, 2026-11-15. CPU-only analysis (GGUF tensor table + recorded per-format
matvec rates). No GPU run was needed or performed for this document.
Reproduce: `python3 $MNT/coding/projects/ornith-prefill-68222e/decode-roofline.py`.

## Model shape (from the GGUF header, not from memory)

| field | value |
|---|---|
| blocks | 49 (0–47 main + 48 = NextN/MTP block) |
| embedding | 3072 |
| experts | 256, `top_k` 8, expert FF 1024, shared expert FF 1024 |
| attention | 32 heads / 2 KV heads, key/value length 256, full attention every 4th layer |
| recurrent (GDN) layers | 36 of 49 |
| file | 45.17 GB, `general.size_label = 256x6.7B` |

## Bytes read per decoded token (one row)

| part | bytes | ms at measured rate | formats |
|---|---:|---:|---|
| dense (attn/SSM/shared/router/norms) | 2.801 GB | 7.35 | Q4_K 2637 MB @380 GB/s, F32 163 MB |
| routed experts, active 8 of 256 | 1.401 GB | 9.05 | IQ2_S 830 MB @150, IQ3_XXS 528 MB @156 |
| output head | 0.620 GB | 1.89 | Q6_K 620 MB @328 |
| **total** | **4.822 GB** | **18.28** | → **54.7 tok/s roofline** |

All 256 experts resident = 44.85 GB, i.e. more than one 32 GB MI50 holds. **The second card
is a capacity requirement, not a speed lever.**

Rates are the recorded d476e7 test-1 numbers (`20261109T1406Z-d476e7-t1-fmt-canonical`,
ggml+HIP, K=3072, M=32768, n=1) for how each *format's* kernel behaves on this card. They are
not our engine's `native_expert_grouped` rate; the rocprofv3 profile is what confirms the
real split. IQ2_S was not in that harness (it aborted), so it is bracketed by IQ3_XXS and IQ1_M.

## Why layer-split decode does not get faster with two cards

1. **A single token is a serial chain.** In layer split, card 0 computes layers 0–24, ships the
   3072-float activation, card 1 computes 25–48. The cards take turns; they are never both
   reading weights for the same token. Token latency ≈ t(card 0) + transfer + t(card 1),
   which is the same as one card reading the whole model at one card's bandwidth. Aggregate
   HBM bandwidth is not summed because there is only one token in flight.
2. **Prefill is the opposite case and does scale.** A chunk carries 512–1024 rows, so patch 05
   runs chunk k+1 on card 0 while chunk k runs on card 1. Both cards stay busy: measured
   1.50× (chunk 1024) and 1.62× (chunk 512) over serial on pp4096.
3. **Measured proof that layer split ≈ one card, on this box:** Flint TP-AMAX qualification
   (run `20261115T1225Z-37e5de-flint-furnace-repack-ab`): single card 58.26 t/s,
   dual-layer 56.70 (−2.7 %), dual-tensor 42.19 (−28 %, host-staged per-layer all-reduce).
   The second card adds nothing to decode; tensor split actively costs.
4. **The one-card alternative is worse for a different reason:** Ornith IQ3_XXS-B with one card
   plus CPU experts peaked at 17.59 t/s (VRAM ceiling, `--n-cpu-moe 22`), because the CPU pool
   computes experts at ~55 GFLOPS. Two cards at 34.11 t/s was a *capacity* fix, not a
   bandwidth win.

So: **prefill is a throughput problem (two cards help), decode is a latency/bandwidth problem
on a serial chain (two cards do not).** Decode speed moves only by reading fewer bytes or
running the same bytes through a faster kernel.

## Where the decode time actually is, and what each lever is worth

The routed-expert matvec is **49 % of the roofline time** and runs at ~150 GB/s while the
dense Q4_K matvecs reach ~380 GB/s. That is the single largest lever:

| expert matvec rate | single-row ceiling | gain |
|---|---:|---:|
| 150 GB/s (today, IQ2_S/IQ3_XXS) | 54.7 tok/s | — |
| 200 GB/s | 61.6 tok/s | +13 % |
| 250 GB/s | 67.4 tok/s | +23 % |
| 300 GB/s | 71.9 tok/s | +31 % |
| 380 GB/s (Q4_K-class) | 77.4 tok/s | +41 % |

This also explains why the furnace GCN repack did not transfer: it repacks Q4_K/Q5_K/Q6_K,
and this model's expert tensors are IQ2_S (gate/up) and IQ3_XXS (down).

MTP3 raises the measured number above the single-row ceiling by amortizing the dense part over
~1+a rows per window; it does not reduce expert bytes, which is why expert-kernel work and
speculation are complementary rather than substitutes.

## Which expert-kernel switches actually apply to this model

Read from `src/kernels/cuda/iq_kernels.cu` (working tree `ornith-q36-2gpu`), for
`n_embd` 3072, `n_ff` 1024, gate/up = IQ2_S (type 22), down = IQ3_XXS (type 18):

| switch | applies here? | why |
|---|---|---|
| `STRATA_EXP_MODE` 7 (**default on gfx906**) | yes, this is the baseline | `kExpModeDefault = 7`; gate/up takes `native_gu_lds_kernel<22,1,true>` (activations in LDS) |
| `STRATA_EXP_MODE=8` | **yes — testable** | `fused_gu` needs `em0 == 8`, `gu_type` 18/21/22/23, `n_ff % 32 == 0`, `!nib_layout`; all hold → `native_gu_fused_kernel<22>` fuses gate/up + SwiGLU + q8_1 into one launch |
| `STRATA_EXP_MODE=1` / `=2` | **yes — testable** | non-LDS AMD layouts: W64 (a row per 64-lane wavefront) and R2 (two rows per warp) |
| `STRATA_HIP_SWIGLU_FUSED=1` | **yes — testable** | on gfx906 the separate SwiGLU and q8_1 passes are the default; this switches to the one-pass kernel, "bitwise the same" per the source |
| `STRATA_GU_SWIGLU=1` | no | `gs_layout` requires `em0 == 0`; at the gfx906 default 7 it is never taken |
| `STRATA_EXPDEC=1` | **no** | `expdec_gu_ok` requires `n_embd == 32*ED_XB` with `ED_XB = 80` → 2560 only; and `expdec_down_ok` needs d_type 20/42, ours is 18 |
| `STRATA_EXPERT_V2K` | no | its geometry gate is `n_embd 2048 / n_ff 512` (q36geo) or `n_embd 2560 / n_ff 640` |
| `STRATA_EXPERT_V2` / `V3` | no | gated on `gu_type 21 && d_type 20 && n_embd 2560 && n_ff 640` |

So the cheap, env-only expert experiments for Ornith are exactly: `EXP_MODE` 8, 1, 2 and
`HIP_SWIGLU_FUSED=1`, all against the mode-7 default on the same binary. Phase 3 of
`sweep-decode.sh` runs those five arms on one real prompt.

One gap worth noting for later: the LDS **down** kernel is gated on `d_type == 42 || d_type == 20`,
so IQ3_XXS down (528 MB/token) does not get the LDS layout; it takes the fallback path.

## Ranked decode candidates (evidence → expected value → risk)

| # | change | evidence | expected | risk |
|---|---|---|---|---|
| 1 | `STRATA_EXP_MODE=8` (fused gate/up: LDS activations + SwiGLU + q8_1 in one launch) | selector applies to gu_type 22; removes two separate launches per layer per window | unknown, env-only | none (same binary, greedy parity check) |
| 2 | `STRATA_Q36_MOE_OUT_4K=1` (fusion of MoE end + next-layer q8_1) | +4.6 % at MTP1 on the synthetic bench (`C5 60.8` vs `C1 58.1`); never measured at MTP3 or on real prompts | +2…5 % | none (env-only) |
| 3 | `STRATA_HIP_SWIGLU_FUSED=1` (one-pass SwiGLU + q8_1 at mode 7) | source says "bitwise the same"; gfx906 keeps the two-pass default | +1…3 % | none (env-only) |
| 4 | `STRATA_EXP_MODE=1` / `=2` (W64 / R2 non-LDS layouts) | alternative lane mappings for the same math | unknown | none (env-only) |
| 5 | LDS **down** kernel for IQ3_XXS | `native_down_lds_kernel` is gated on `d_type == 20 \|\| 42`; IQ3_XXS (18) falls through to the generic `launch_down<18>`. Down is 528 MB/token ≈ 3.4 ms of 18.3 ms (19 %) | up to ~9 % if down reaches 300 GB/s | **code change** in the kernel; needs the profile first |
| 6 | device-side chained draft forwarding | `spec_step` does 5 host syncs per MTP3 window, but the draft steps are ~1 ms of a ~57 ms window at 65 t/s | ~1 % | code change, pinned-staging lifetime hazard |

Items 1–4 are pure environment switches on the already-built binary and are what phase 3 of
`sweep-decode.sh` measures. Item 5 is the only structural change the byte budget justifies, and
it must be confirmed by `rocprofv3 --kernel-trace` before any code is written.

## Other axes, beyond "make the expert kernel faster"

The 4.82 GB/token wall is the wall for **one token stream**. Four other axes exist, and two of them
are cheaper than any kernel work.

### A. Amortize the weight reads over more tokens per window (no kernel change)

MTP3 already does this inside one request: a window carries ~3.7 tokens instead of 1, which is why
MTP3 measures 65.4 t/s against 43.0 for MTP0. The engine can do the same **across requests**:
`--batch N` / `--slots N` keeps N session slots "decoding together" (`q36_engine.cu:5616`, `n_sess`,
`kVerify` slots, one KV per slot) and `--batch-mtp` makes each slot verify an MTP proposal. With
`--batch 2` + MTP3 a window carries 2 x (1+3) = 8 rows and the weights are read once for ~7.4 tokens.
That is the largest cheap lever for **aggregate** throughput (parallel OMP tool calls / subagents);
it does not improve single-stream latency. Needs `--serve` plus concurrent clients, and ~+1.6 GB
VRAM for the second 32K f16 KV.

### B. Read fewer bytes: every Ornith quant on this box, measured against the same byte budget

| quant | file | dense | experts (active) | GB/token | single-row ceiling |
|---|---:|---|---|---:|---:|
| **AD-D4 (current)** | 45.17 GB | Q4_K 2.64 GB | IQ2_S + IQ3_XXS | **4.82** | **54.7 t/s** |
| AD-IQ2_S-IQ2_XS | 42.81 GB | **Q8_0 4.87 GB** | IQ2_S + IQ2_XS | 7.19 | 49.8 t/s |
| IQ3_XXS-B | 51.7 GB (2 shards) | — | IQ3_XXS | larger | slower |

The smaller *file* is the slower *decode*: its dense/attention weights are Q8_0, and dense is read
every token. **D4 is already the decode-optimal quant on this machine.** The only remaining byte cut
is a requant of the experts to IQ1_M-class (1.75 bpw, the lowest ns/weight of the resident-able
formats per d476e7 test 1: 1.71 vs 2.46 for IQ3_XXS), which costs quality and needs a new file.

### C. Stop paying for the draft head three times per window

The NextN/MTP block uses the **main** output head (`q36_engine.cu:1057`, `head_draft`). So an MTP3
window reads the 620 MB Q6_K head four times: once for the 4-row verify window and once per draft.
That is 2.48 GB per window = 7.6 ms of a ~56.6 ms window at 65.4 t/s, **13 % of decode**.

- **Cheap version:** keep a Q4_0 copy of the head (340 MB, 380 GB/s) for drafting only. Draft cost
  1.9 ms -> 0.9 ms each, saving ~3.0 ms per window ≈ **+5 %** decode, +340 MB VRAM.
- **Bigger version:** `--draft-vocab N` is dead on this model because the partial-head kernel needs
  a Q8_0 head (type 8) and Ornith's is Q6_K (type 14). Extending that kernel to Q6_K would read
  N/248320 of the head per draft; at N = 32768 that is 82 MB instead of 620 MB ≈ **+9 %**, at the
  risk of lower draft acceptance for tokens outside the restricted set.

### D. Hardware: the memory clock is the only real bandwidth lever

Decode is bandwidth-bound and MCLK is pinned at 1000 MHz. `staging/mclk/` holds runtime pp_table
variants at 1050/1100/1150/1180 MHz (4 bytes, `FreqTableUclk[2..3]`). 1100 MHz was applied on
2026-11-13 and reverted after a junction-90 °C trip during a 65K prefill, **with no throughput
result ever recorded**. Approval-gated, unsupported, and card 45 logs corrected ECC errors.

### E. Algorithmic: lookup decoding

`STRATA_Q36_LOOKUP=1` (prompt lookup decoding) can raise accepted tokens per window on repetitive
text such as code review, with no model change and no kernel work. Free to test; known to regress
novel-code work, so it has to be gated on task type.

## External research: what other gfx906 operators measured

Two public gfx906 projects are worth citing because they measured the same wall on the same
silicon. Neither is our engine; both are evidence about the hardware, not about our code.

**hipfire, "gfx906 decode investigation" (MI50, 9B Q4, 2026-05-05).** Decode is **memory-level
parallelism bound, not bandwidth bound**: their hot GEMVs sit at 26–41 % VALUBusy with 4 % memory
stall, and PMC shows only **40–47 % L2 hit** on the weight streams (weights are read once, no reuse
within or across tokens). Occupancy was ruled out (8 waves/SIMD of headroom, zero spills). Their one
shipped win was **across-quad weight prefetch** — software-pipelining the next iteration's loads —
for **+4.8 % end-to-end** on the residual GEMV, flat on the other three kernels because the added
registers crossed a wave-occupancy boundary. Their conclusion: the remaining lever is a dp4a port,
not more parallelism.

**exabit, gfx906 tuning on 4 × Vega 20.** Decode on four dies costs 21.5 ms/token, split as
**11.2 ms in matvec kernels at 604 GB/s (68 % of HBM)**, **5.8 ms in ~1,300 small kernels**
(quantisation, norms, residual adds, the linear-attention chain) and 1.1 ms idle — the die is busy
95 % of the token. Their ranked order is **kernel fusion first, then the collective, then batch-1
matvec bandwidth**. Also measured there: HIP graphs are worth +7 % single-stream decode (our engine
already defaults `use_graph = true`), f16 KV is 18–39 % faster than q8_0 at depth (already our
setting), and the power-cap curve is 185 W within 2 %, 170 W within 5 %, 140 W within 8.9 % of 200 W
— i.e. **our 150 W cap plausibly costs ~5–8 % of decode**, which is a user-approval question, not a
kernel question.

What this changes for us: the 49 % expert share in the byte budget is a *bytes* statement. The
kernel-level statement is that these kernels are latency/MLP bound at roughly 150 GB/s effective,
and the two proven lever families are (a) fewer, fatter kernels — fusion — and (b) software
pipelining of the weight stream. Both are code changes that must be validated against the profile,
not guessed at.
