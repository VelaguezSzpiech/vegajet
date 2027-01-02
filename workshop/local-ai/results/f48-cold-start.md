# F48 cold-start pair — no-draft vs MTP n3 at 68 K

Date: 2026-11-08. Second attempt (`f48-run2`); the first attempt was void because the
MTP arm lacked `-ctk q8_0 -ctv q8_0` and died with `server exited before readiness`
(F67). Both arms here carry q8_0 KV.

Purpose: prove that an **MTP n3 arm survives a cold start at 68 K** (the f16 KV failure
mode of F67), and recover the cold-start decode ratio with both arms matched on KV
precision. It is a mechanism/robustness test, not the primary source for the MTP
speedup — F53 and the post-reboot reproduction already cover that.

## Configuration

Both arms, identical except for drafting:

    --mode server --mixed --ncmoe 6 --split 42,6 --ctx 73728 --cap 100
    -ub 1024 -ctk q8_0 -ctv q8_0 --moe-cache-mib 0

MTP arm adds:

    --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
    -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3

## Per-arm result

| arm | start j/e (°C) | end j/e (°C) | peak j/e/hbm (°C) | peak power | sclk med | samples | turns |
|---|---|---|---|---|---|---|---|
| coldstart-nodraft | 34.0 / 33.0 | 50.0 / 48.0 | 65 / 53 / 55 | 169 W | 1315 MHz | 399 | 3 |
| coldstart-mtp | 36.0 / 35.0 | 45.0 / 44.0 | 65 / 53 / 55 | 184 W | 1276 MHz | 398 | 3 |

Cooldown reached 36 °C before the MTP arm; the no-draft arm started at 34 °C.
Both arms peaked at the same junction/edge/HBM maxima, so neither ran materially
hotter at the board level despite different power draw.

## Throughput

Decode, three turns per arm (t/s):

| arm | turn 1 | turn 2 | turn 3 | mean |
|---|---|---|---|---|
| coldstart-nodraft | 16.36 | 16.16 | 16.41 | **16.31** |
| coldstart-mtp | 27.69 | 29.61 | 29.09 | **28.80** |

Turn 1 of the MTP arm drags the mean down (drafter cold-load); the steady-state ratio
is turn 2–3, 29.61 and 29.09 against 16.16–16.41.

Prefill (cold) — no meaningful regression: 229.89 vs 218.62 t/s (−4.9 %). Draft
acceptance on the last request: **0.929** (262 accepted / 282 generated), mean draft
length 3.79; earlier request 0.947, mean 3.84.

## ab_compare verdict

```
                             A             B       delta
label            f48-1937-cold 184636-f48-19
outcome              completed     completed
turns                        3             3
prefill cold t/s        229.89        218.62       -4.9%
prefill med t/s          61.76         60.69       -1.7%  (mixes cached turns - prefer 'cold')
decode t/s               16.36         29.09      +77.8%
peak edge                 53.0          53.0
peak jct                  65.0          65.0
peak hbm                  55.0          55.0
peak power               169.0         184.0
sclk lo/med/hi      1038/1315/1714   921/1276/1716
mclk lo/med/hi       350/1000/1000   800/1000/1000
power match                  15.0W  GATE FAIL (>2 W apart)

A decode reps: 16.36, 16.16, 16.41
B decode reps: 27.69, 29.61, 29.09

VERDICT: B better by +77.8% — clears the 5% bar
GATE: NOT ADMISSIBLE — winner drew 15 W more peak power (184 vs 169 W)
```

**Exit code 4.** Recorded as-is; the gain may not be *adopted* on this pair alone.

### Why the gate fails, and what it does and does not invalidate

The gate exists to stop a winner being credited for simply running harder. That
failure mode is excluded here: the MTP arm ran at a **lower** median SCLK
(1276 vs 1315 MHz) and still produced +77.8 %. The extra 15 W is the mechanism —
draft-model work and the 3-token verification batch per emitted token — not a card
pushed into a faster power state.

So this pair establishes cold-start **viability and ratio**, and it does not, by
itself, establish the adoption case. That case rests on the earlier matched
measurements: F53 (q8_0 KV + MTP, 29.88 → 29.66, −0.7 %, exit 1 with gate OK) and
the post-reboot reproduction (29.78 vs 29.88 t/s).

## Reconciliation with the +81 % claim

The standing claim is +81.1 % at 68 K (16.50 → 29.88). This pair measures
**+76.6 % on the 3-turn mean** (16.31 → 28.80) and **+77.8 % on the last-turn ratio**
(16.36 → 29.09). Both are within a few points of it and on the same side of the 5 %
bar; the difference is the cold-start drafter penalty on turn 1, which the earlier
warm runs did not carry. No contradiction: **claim holds, magnitude reproduced at
the low end**.

## F67 confirmed

The MTP arm initialised with q8_0 KV and completed 3 turns at 73,728 ctx with no
`cudaMalloc failed` and no `failed to create MTP context`. The f16 KV configuration
still fails (F67), so `-ctk q8_0 -ctv q8_0` remains **mandatory** for MTP at this depth.

## Tooling defect found and fixed

`scripts/cold_start_pair.py` exited **1** and wrote **no report** even though both
arms completed. Cause: `run_arm` derives its comparison input from
`results/flash-*<label>.summary.json`; the MTP arm's summary was never written
(`scripts/mi50-flash-test.py` writes it as its final statement, after the container
stops — the write was lost), so `base` was `None` and the script took the
`MISSING ARTIFACTS` branch, discarding a valid 398-sample measurement.

Fix: `scripts/resynth_summary.py` rebuilds a summary from the telemetry CSV
(peaks, loaded clock ranges, fan, VRAM, NVIDIA peaks) and marks
`"synthesized": true` with `synth_source`, so a synthesized file is always
distinguishable from a harness-written one. It was used for the MTP arm here.

## Evidence

- `results/flash-20261108-183708-f48-1937-coldstart-nodraft.{csv,summary.json,log}`
- `results/flash-20261108-184636-f48-1937-coldstart-mtp.{csv,summary.json(synthesized),log}`
