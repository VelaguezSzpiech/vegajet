# Four-arm stacked selector audit

This CPU-only review covers `radix.cpp`, the four launch scripts, the selector directory, the staged source, and the saved measurements from the separate reservation owner. I did not start an engine, GPU job, server or Pi session.

## Scope and implementation

* I reproduced the generated source and scripts in memory from `more.cpp` and the short-context code in `phase.cpp`. The two added output-path checks in the live wave launcher were the only difference on first inspection. The launcher checks its output directory, log and telemetry filenames before requesting a 175 W reservation. The earlier failed `radix.log` records a filename collision before engine startup. The measured run is `idxwave.log`.
* The 118 selector objects comprise all 117 prior `all8/modules` objects byte-for-byte, plus `long20_vj_m5n_stacked_select.co`. Its SHA-256 is `90a364487e4071e2ed0ea71930db9726077112f6261bcda2b82ec25197367009`. This matches `index/shared16.co`, `index/release16.co`, `releases/candidate.co` and the new n32select object. The direct latent module matched the measured INT8 module and n32wire at `09057ecb9164e436ef2ffff06e644258f255c1c372708335ec9b979c00f6e1a0`.
* The selector uses 1024 threads in 16 waves. The histogram reset covers every active bin of 16 padded shards. A full input has exactly 16 or 32 elements per thread. The two packed 16-bit counters are bounded by 32,768 and ties retain source order. The code only enters for a stacked lane step with 2048 selections and at most 30 rows, inside the existing fixed 32768/16384-column coarse scan. Other widths, prefill and short context keep the earlier dispatch. The ordinary 32-row prefill path and the 143456 and 8160 checkpoint setup match the previous phase driver.
* The strict gate passed with 42 VGPR, 55 SGPR, 16,520 bytes LDS and zero scratch. Manifest and captured score checks passed. I reran the scalar reference and layout emulators for 532,480 captured and 65,536 adversarial indices per candidate. All matched. An empty capture was rejected before device setup. Saved Card 0 evidence records 41 alternating pairs per captured matrix and exact selected indices.
* Side 0 uses Q8. Side 1 adds the selector. Side 2 uses full INT8 and side 3 adds the selector to that. All four use the row-fused expert path. The mode switch flushes prior work. The speed arms use ten simultaneous lanes and 256 generated positions. The 250K pair order is ABBA in each exchange format with policy 5 and K=2. K=1 and K=2 without policy 5 run in ABBA order on each selector candidate.

## Quality and token parity

I checked every teacher logit against the previous same-format control using `cmp` on both complete traces. Independently recomputing full-vocabulary KL in float64 against the stock 640-position trace gave the following results. Each width from 1 to 3 reported zero rank-position differences.

| Format | Top 1 | Mean KL | Visible recall | Tokens per recall |
|---|---:|---:|---|---:|
| Q8 | 638/640 | 0.000800194202 | 3/3 × 10 | 366 |
| Full INT8 | 634/640 | 0.001746869479 | 3/3 × 10 | 560 |

All 20 recall token streams match their corresponding earlier control. Each lane had a 249984-token cached prefix and all three required strings in visible text.

All 20,480 positions in the eight 250K Q8 speed arms matched the earlier Q8 run. In the full INT8 policy 5 arms, both controls and one selector run matched all 2560 positions of the prior control. The other selector run differed only at positions 252–256 on lane 4. The first difference coincided with M7 versus M11 in the previous control and M15 in the same selector's repeat. This crosses the M9 threshold where INT8 falls back to the existing exchange. Both K=1 arms and one K=2 policy 0 arm also had late differences from their earlier same-format controls, first at position 252 or 248, all crossing the same threshold. The earlier INT8 control already shows such differences across its own K=1 repeats. Fixed-width logits and recall stayed exact. Free generation on INT8 can vary with the batch tail.

## Measured 250K effects

The table gives the median of two per-arm measurements for each rate. Each speed arm generated 256 positions per chat. The numerator for timed decode excludes the first token. The whole-step cells are the means of two 32-step wall measurements in forward and reverse arm order. Profiled steps were excluded.

| Side | Exchange and selector | Median | Slowest | Visible | Tokens/round | M20 ms | M30 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Q8 control | 81.3322 | 80.4358 | 13.5404 | 1.5516 | 18.456550 | 24.926930 |
| 1 | Q8 selector | 84.3078 | 83.6249 | 14.0577 | 1.5361 | 17.719665 | 24.224975 |
| 2 | INT8 control | 84.1839 | 82.8564 | 15.2464 | 1.5389 | 17.459560 | 23.355570 |
| 3 | INT8 selector | 88.3014 | 86.7098 | 15.9384 | 1.5450 | 16.736635 | 22.649115 |

The selector saved 0.736885/0.701955 ms per M20/M30 Q8 step and 0.722925/0.706455 ms with full INT8. All three ranks reported the expected selector symbol with 96 launches in 12 profiled steps. Rank-mean selector times fell from 1.121/1.184 to 0.395/0.469 ms on Q8 and from 1.130/1.214 to 0.399/0.477 ms on INT8. Both wall samples have the same oracle mismatch counts in each pair, 0/0 for Q8 and 9/18 against Q8 for INT8.

At 250K, K=2 policy 5 led K=1 and K=2 policy 0 on both median and slowest. Q8 K=1 measured 83.7615/82.1916 and K=2 policy 0 measured 83.5614/81.5970. INT8 K=1 measured 87.5354/86.3276 and K=2 policy 0 measured 86.7265/84.1501.

## Short contexts and verification

All 25,600 short-context positions matched their earlier Q8 streams, including both policy 5 repeats against the older K=2 baseline. At 143479 prompt tokens, lane 7 ended precisely at generated position 256 with EOS. At 8183, only lane 0 exposed any visible text in the first 256 positions. All 8K arms therefore have median visible throughput zero. The short trials are diagnostic.

| Context | K and policy | Median | Slowest | Visible |
|---|---|---:|---:|---:|
| 143479 | K1 p0 | 83.7452 | 82.9209 | 27.0548 |
| 143479 | K2 p5 | 84.1563 | 83.1370 | 27.1040 |
| 143479 | K2 p0 | 84.1596 | 82.2765 | 27.1417 |
| 8183 | K1 p0 | 83.3835 | 82.4016 | 0 |
| 8183 | K2 p5 | 84.3303 | 82.6959 | 0 |
| 8183 | K2 p0 | 83.0057 | 80.4294 | 0 |

I replayed 26 complete cohorts, 4,484 rounds and 43,570 lane-round records. All speed outputs have 256 positions. Reconstructed widths, accepted counts, K histograms, 32-row chunks, cached prefixes and elapsed times agree with engine reports. Maximum absolute elapsed error was 0.000499 ms. An in-memory negative test replacing a decode duration with 0.001 ms failed as expected. The replay is in `checks/legacy/idx_parity.py` and its saved output is in `checks/legacy/idx_parity.log`.

The job records a 175 W cap and 1140 MHz MCLK. The existing monitor checks both and zero UE/DE on each sample. Its 2,413 samples reached at most 28.38135 GiB per card, 78 °C junction and 69 °C HBM. The 28 engine thermal summaries and final report each record zero pause. The release line reports zero errors. This check uses the reservation owner's logs. Live multi-turn cache validation and production launcher selection are separate checks.

## Findings and verdict

P0 count 0. P1 count 0. P2 count 1. The new `radix-wave` checks for existing output directories and telemetry files, but regeneration from `radix.py` still uses the older `more-wave` template without those two extra checks. Preserve the checks on regeneration.

**PASS** for the measured selector on both exchange paths. The verified gains exceed 0.5 ms per whole step at both row counts. Q8 remains the lossless path. Turbo's variable-width tail caveat is recorded above.

