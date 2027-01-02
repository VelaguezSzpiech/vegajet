# Ornith benchmark baseline — read this before quoting any Ornith decode number

Session 68222e, 2026-11-15. This file exists because a session confused the *benchmark* number with
*real-use* decode and then compared it against a different engine's numbers. Do not repeat that.

## The two numbers we are trying to beat

| what | number | harness | where |
|---|---:|---|---|
| **decode** | **65.4 t/s** | `benchC` arm **C7** | `results/benchmarks.md`, "benchC (decode, tg128 medians)" |
| **prefill** | **525.5 t/s** | `benchP`, pp4096 / chunk 1024 / piped | `results/benchmarks.md`, "benchP with Track D + D2" |

The quiet re-run of the prefill cell is **523.1 t/s** (`20261115T1108Z-68222e-quiet-prefill`); either is the bar.

## What those numbers are, exactly

`benchC` decodes **256 tokens from a synthetic token list** (`1000 + i*37`) with `--max-new 256`, three
interleaved rounds, median. Its output degenerates into a repeating pattern (`29 198 510 596`), which the
MTP head predicts almost perfectly: **98 % acceptance**. That is where 65.4 comes from.

**65.4 is therefore a benchmark figure, not a real-use figure.** The same binary, same flags, on a real
2406-token prompt gives **35.7 t/s at 41 % acceptance** (MTP3), and **41.8 t/s** at MTP2
(run `20261115T1146Z-68222e-ornith-decode-ab`). Both statements are true at once; they answer different
questions.

## The rule

1. **To claim an Ornith decode improvement, beat 65.4 in `benchC`'s own harness** — same synthetic prompt,
   `--max-new 256`, medians, same context. Nothing else is comparable to it.
2. **Do not compare against llama.cpp numbers** (42.31 / 39.67 / 48.44 t/s from 9de4c4 and 1ba150). Those
   are a different engine, different quant and different workload. They are context, not the bar.
3. **Report real-prompt numbers separately** and label them as such. They are the honest picture of what a
   user feels; they are not the benchmark.
4. **Add on top of the existing setup; do not re-derive it.** The baseline configuration is:

```
HSA_ENABLE_SDMA=0 \
ROCBLAS_TENSILE_LIBPATH=$HOME/gfx906-tensile-63 \
STRATA_DENSE_MMQ=1 STRATA_Q36_SPLIT_MMQ=1 STRATA_Q36_PREFILL_PIPE=1 \
strata --model Ornith-122B-AD-D4.gguf --gpu 0,1 --layer-split 25 \
       --max-context 32768 --chunk 1024 --mtp 3 --max-new 256
```

`SPLIT_MMQ` is the prefill lever (pp512 232.9→287.0, pp2048 228.7→281.5). `PREFILL_PIPE` is the two-card
chunk pipeline (1.50× at chunk 1024, 1.62× at 512) and **requires `HSA_ENABLE_SDMA=0`** to stay bitwise
correct. f16 KV (`-ctk f16 -ctv f16`) is worth +30 % over q8_0 at depth.

**None of the engine's built-in defaults apply on gfx906** — `arch_defaults.cpp` only fills tables for
gfx12 and gfx1151, so every optimization in the upstream engine is off for us unless it is named.

## Arms defined but never measured

- **C8 = MTP3 + `STRATA_Q36_MOE_OUT_4K=1`** — the direct "add on top of C7" arm. `benchC.sh` defines it;
  no median was ever recorded. `MOE_OUT_4K` is +4.6 % at MTP1 (C5 60.8 vs C1 58.1), so C8 is the first
  thing to run.

## Flags still available on top of the baseline

| flag | targets | evidence |
|---|---|---|
| `STRATA_Q36_MOE_OUT_4K=1` | fused MoE end + next-layer q8_1 | +4.6 % at MTP1; never measured at MTP3 |
| `STRATA_Q6_PACKED=1` | packed Q6_K output head (620 MB read 4× per MTP3 window) | bitwise-equal by design; a gfx1151 default, never tried on gfx906 |
| `STRATA_EXP_MODE=8` | fused gate/up (LDS + SwiGLU + q8_1, one launch) | +3.1 % real text, greedy parity clean |
| `STRATA_HIP_SWIGLU_FUSED=1` | one-pass SwiGLU + q8_1 | +2.2 % real text |
| `STRATA_Q36_LOOKUP=1` | prompt lookup decoding | +2.2 % real text; can regress novel code |
| `--mtp 2` | draft depth | 41.8 vs 35.7 real text, but 46.1 vs 65.4 in benchC — measure in-harness |
| `--draft-vocab N` + `STRATA_Q36_DRAFT_WIDE=1` | partial-vocab draft head | needs the patched build |

Measured and rejected: `STRATA_EXP_MODE=1` (W64) — **changed the greedy ids** and doubled prefill; it is a
correctness defect, not a tuning option. `--pipeline-windows 2` (C4) regressed decode to 56.2.

## Measured and closed

- **Power cap above 150 W: nothing.** Matched series on this box: 100 W 29.10 → 150 W 30.29 → 225 W
  29.54 t/s, sclk 1486→1622→1696 MHz. Flat above 150 W; do not spend a window on it.
- **A smaller quant is slower.** AD-IQ2_S-IQ2_XS (42.81 GB) has **Q8_0 dense** weights: 7.19 GB/token →
  49.8 t/s roofline, against AD-D4's 4.82 GB/token → 54.7 t/s. D4 is the decode-optimal quant on this box.
- **The second card is capacity, not decode speed.** Layer split makes the cards take turns on a serial
  token chain (Flint on this box: single 58.26, dual-layer 56.70, dual-tensor 42.19 t/s). It is required
  because all 256 experts are 44.85 GB and one MI50 holds 32 GB. Prefill is the opposite and does scale.

## Related documents

- `results/ornith-decode-roofline-68222e.md` — byte budget, roofline, why decode does not scale with cards.
- `results/ornith-decode-optimization-68222e-2026-11-15.md` — the consolidated lever list with status.
- `results/benchmarks.md` — every recorded number, with run ids.
