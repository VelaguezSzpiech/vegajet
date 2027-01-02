# Ornith decode optimization — consolidated report (session 68222e, 2026-11-15)

Audience: the administrative session. Everything below is measured on this box unless it says otherwise.
Reproduce: `~/code/ornith-prefill-68222e/` (scripts), `results/runs/` (recorded runs), `results/benchmarks.md`.

## 1. The headline correction

The engine's advertised decode figure was **65.4 t/s** (benchC arm C7, MTP3). That number does not survive real
text. On a real 2406-token prompt the same binary, same flags, gives **35.7 t/s** with **41 % MTP acceptance**
(141 of 342 drafts) — *below* the ~42 t/s baseline established by earlier sessions (9de4c4: 42.31 short / 39.67 at
4K; 48.44 on a real OMP turn with f16 KV).

Cause: benchC's prompt produces a degenerate repeating output (`29 198 510 596`), which the MTP head predicts almost
perfectly. 98 % acceptance at depth 3 is an artifact. On prose, depth 3 pays for four rows of expert traffic to
produce ~2.2 tokens.

## 2. What the real-prompt screen measured

Run `20261115T1146Z-68222e-ornith-decode-ab`, 2× MI50 layer-split 25, 32K ctx, chunk 1024, `HSA_ENABLE_SDMA=0`,
dense MMQ, split-MMQ off, prefill pipeline off, 150 W, 256 generated tokens.

| arm | config | t/s | vs base | acceptance | ms/cycle | parity |
|---|---|---:|---:|---|---:|---|
| a0 | MTP3 | 35.7 | — | 41 % | 62.90 | — |
| a1 | + `MOE_OUT_4K` (benchC C8, never before measured) | 35.8 | +0.3 % | 41 % | 62.71 | equal |
| a2 | + `EXP_MODE=8` | 36.8 | +3.1 % | 41 % | 60.99 | equal |
| a3 | + `HIP_SWIGLU_FUSED` | 36.5 | +2.2 % | 41 % | 61.49 | equal |
| a4 | + `LOOKUP` | 36.5 | +2.2 % | 41 % | 61.50 | equal |
| **a5** | **MTP2 + fusion** | **41.8** | **+17.1 %** | 52 % | 49.03 | equal |
| a6 | MTP4 + fusion | 32.6 | −8.7 % | 35 % | 74.13 | equal |
| a7 | + `EXP_MODE=1` (W64) | 31.7 | −11.2 % | 48 % | 76.89 | **diverged** |

Decisions: **keep MTP2**; keep `EXP_MODE=8` (+3.1 %, free, parity clean); **drop `EXP_MODE=1`** — it changed the
greedy ids and doubled prefill (20.7 s vs 10.5 s), so it is a correctness defect, not a tuning option.

## 3. Why decode is where it is (byte budget + roofline)

From the GGUF tensor table (`decode-roofline.py`), per decoded token: dense 2.801 GB (Q4_K @ ~380 GB/s) +
routed experts 1.401 GB (IQ2_S @ ~150, IQ3_XXS @ ~156) + head 0.620 GB (Q6_K @ ~328) = **4.82 GB → 18.3 ms →
54.7 t/s single-row ceiling**. All 256 experts are 44.85 GB, so one 32 GB MI50 cannot hold the model: **the second
card is capacity, not speed**. In layer split the two cards take turns on a serial token chain, which is why decode
does not scale with the second card — measured on this box with Flint: single 58.26, dual-layer 56.70, dual-tensor
42.19 t/s. Prefill is the opposite (512–1024 rows per chunk keep both cards busy): **523 t/s piped vs 348.6 serial
at pp4096/chunk1024, 1.50×**.

The routed-expert matvec is **49 % of the roofline time at ~150 GB/s** while dense Q4_K reaches ~380. That is the
single largest structural gap.

## 4. Levers, with status

| # | lever | expected | status |
|---|---|---|---|
| 1 | MTP depth = 2 on real text | **+17 %** | **measured, adopt** |
| 2 | `EXP_MODE=8` fused gate/up | +3.1 % | measured, parity clean, adopt |
| 3 | Partial-vocab draft head (Q6_K) | +5…9 % | **patched, building** |
| 4 | Adaptive MTP depth (EWMA, break-even 2) | protects against the acceptance cliff | **patched, building** |
| 5 | LDS down kernel for IQ3_XXS | up to +9 % | needs the profile first |
| 6 | Across-quad weight prefetch | +4.8 % on that kernel (hipfire, MI50) | needs the profile first |
| 7 | `--batch 2` + `--batch-mtp` | up to ~1.8× **aggregate** | not started |
| 8 | Fuse remaining small kernels | up to +5 % | needs the profile first |
| — | Power cap above 150 W | **nothing** | **withdrawn: measured flat above 150 W** (100 W 29.10 → 150 W 30.29 → 225 W 29.54 t/s) |
| — | MCLK 1000 → 1100/1180 MHz | +10…18 % bandwidth | approval-gated, **untested** (one attempt tripped junction 90 °C, no result recorded) |
| — | "Smaller quant" | **worse** | measured: AD-IQ2_S-IQ2_XS has Q8_0 dense → 7.19 GB/token → 49.8 t/s ceiling vs D4's 54.7 |

## 5. What is running now

A patched engine is being built in a **separate tree** (`$MNT/coding/projects/ornith-decode-68222e`), leaving the
measured baseline binary untouched:

- **P1** partial-vocab draft head: `native_mmvq` takes `n_out`, so a draft reads `draft_n/n_vocab` of the 620 MB
  Q6_K head instead of all of it. `--draft-vocab` is dead today only because the subset path is gated on Q8_0.
- **P3** adaptive depth: EWMA of accepted drafts per window; below break-even it drops to depth 1.

Planned GPU work when a slot is available: depth run (MTP0/1/2 and MTP2+`EXP_MODE=8` on two real prompts), then the
patched A/B (baseline vs adaptive vs `--draft-vocab` 32K/64K), then a rocprofv3 profile to aim levers 5/6/8.

## 6. Standing constraints honoured

150 W per card, all five guards active, no latches, no clock/voltage/fan/firmware changes, no subagents, baseline
binary and original source tree untouched, every run recorded with manifest + telemetry, GPU released to 37e5de
between windows.
